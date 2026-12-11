"""Monthly AI picks, published before trading and scored afterwards against the Nasdaq-100.

Frozen rules (picks-v2, from the January 2027 decision):
  Universe  the 20 largest US companies by market cap on 2024-12-31 (fixed before the test period).
  Ranking   the 3-model ensemble from direction_US (Gradient Boosting + Random Forest + Dense-LSTM):
            chance of being higher in 1 month.
  picks-v1 (December 2026) ranked with Logistic + Gradient Boosting + Random Forest. Its record stays
  in the log untouched; the live score counts only the current version.
  Portfolio the 5 highest, equal money, held until the next monthly decision.
  Decision  on the last trading day of each month (or the first run of a month if that was missed).
  Entry     the first close AFTER the day the decision was committed, so the record always comes first.
  Exit      the entry close of the next decision.

Scoring: Top 5 vs Nasdaq-100 (QQQ), S&P 500 (SPY), all 20 equally and the AI's bottom 5;
rank accuracy (IC) between the AI's order and the real order; t-values say when luck can be ruled out.
Prices are split-adjusted closes without dividends, the same for every line.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

import daily_US as base
import direction_US as dr

PICKS_VERSION = "picks-v2"
PICK_UNIVERSE = ["AAPL", "NVDA", "MSFT", "GOOGL", "AMZN", "META", "TSLA", "AVGO", "BRK-B", "LLY",
                 "WMT", "JPM", "V", "MA", "XOM", "ORCL", "UNH", "COST", "PG", "HD"]
UNIVERSE_DATE = "2024-12-31"
TOP_N = 5
H = 21
SIM_START = "2024-12-31"
PICK_KEY = ["HoldMonth", "Ticker"]
RANDOM_DRAWS = 5000


def hold_month(day):
    """The month a decision taken at the close of `day` is for."""
    return (pd.Timestamp(day) + pd.offsets.BDay(1)).to_period("M")


def should_decide(day, log):
    """Decide at a month-end close, or catch up early in a month whose decision is missing."""
    day = pd.Timestamp(day)
    month = str(hold_month(day))
    if len(log) and month in set(log.HoldMonth.astype(str)):
        return False
    month_end = (day + pd.offsets.BDay(1)).month != day.month
    return month_end or day.day <= 7


def rank_day(usable, cols, calendar, day, train_through=None):
    """AI chance of rising in a month for every stock on `day`, trained only on finished outcomes."""
    if train_through is None:
        train = dr.known_training(usable, calendar, day)
    else:
        i = calendar.get_loc(day)
        train = usable.loc[(usable.Date >= calendar[max(0, i - dr.TRAIN_SESSIONS)])
            & (usable.TargetDate <= day) & usable.ActualReturn.notna()]
    test = usable.loc[usable.Date == day]
    if test.empty or train.Up.nunique() < 2:
        return pd.DataFrame()
    p = dr.predict_block(train, test, cols)["Ensemble"]
    r = pd.DataFrame({"Ticker": test.Ticker.to_numpy(), "ProbUp": p, "Close": test.Close.to_numpy()})
    r = r.sort_values(["ProbUp", "Ticker"], ascending=[False, True]).reset_index(drop=True)
    r["Rank"] = np.arange(1, len(r) + 1)
    r["Group"] = np.where(r.Rank <= TOP_N, "Top", np.where(r.Rank > len(r) - TOP_N, "Bottom", "Middle"))
    return r


def decision_rows(ranked, day, recorded_at):
    f = ranked.copy()
    f.insert(0, "HoldMonth", str(hold_month(day)))
    f.insert(1, "DecisionDate", pd.Timestamp(day).strftime("%Y-%m-%d"))
    f["RecordedAtUTC"], f["Version"] = recorded_at, PICKS_VERSION
    return f


def entry_date(calendar, after_day):
    """First trading day strictly after `after_day`."""
    later = calendar[calendar > pd.Timestamp(after_day).normalize()]
    return later[0] if len(later) else None


def score_months(log, closes, calendar, simulated=False):
    """One row per decision: returns from entry to the next entry (or to the latest close, still open)."""
    if log is None or not len(log):
        return pd.DataFrame()
    log = log.copy()
    if simulated:
        log["After"] = pd.to_datetime(log.DecisionDate)
    else:  # live: the trade can only start after the record existed
        log["After"] = pd.to_datetime(log.RecordedAtUTC.str[:10])
    months = log.groupby("HoldMonth", sort=True).After.max()
    entries = {m: entry_date(calendar, d) for m, d in months.items()}
    order = sorted(m for m, e in entries.items() if e is not None)
    rows = []
    for i, m in enumerate(order):
        a = entries[m]
        b = entries[order[i + 1]] if i + 1 < len(order) else calendar[-1]
        if b <= a:
            continue
        g = log.loc[log.HoldMonth == m].set_index("Ticker")
        ret = (closes.loc[b, g.index] / closes.loc[a, g.index] - 1).astype(float)
        top, bottom = ret[g.Group == "Top"], ret[g.Group == "Bottom"]
        ic = pd.Series(g.ProbUp).rank().corr(ret.rank()) if ret.notna().sum() > 3 else np.nan
        rows.append({"HoldMonth": m, "Entry": a.date(), "Exit": b.date(), "Open": i + 1 == len(order),
            "Top5": top.mean(), "Bottom5": bottom.mean(), "All20": ret.mean(),
            "QQQ": closes.loc[b, "QQQ"] / closes.loc[a, "QQQ"] - 1, "SPY": closes.loc[b, "SPY"] / closes.loc[a, "SPY"] - 1,
            "IC": ic, "Picks": ", ".join(top.index)})
    return pd.DataFrame(rows)


def tvalue(x):
    x = pd.Series(x).dropna()
    return float(x.mean() / x.std() * np.sqrt(len(x))) if len(x) > 2 and x.std() > 0 else np.nan


def summary(months):
    done = months.loc[~months.Open] if len(months) else months
    if not len(done):
        return {"Months": 0}
    grow = lambda c: float((1 + done[c]).prod() - 1)
    ex = done.Top5 - done.QQQ
    eq = (1 + done.Top5).cumprod()
    return {"Months": len(done), "Top5": grow("Top5"), "QQQ": grow("QQQ"), "SPY": grow("SPY"), "All20": grow("All20"),
        "Bottom5": grow("Bottom5"), "BeatQQQPct": float(100 * (ex > 0).mean()), "ExcessPerMonth": float(ex.mean()),
        "ExcessT": tvalue(ex), "IC": float(done.IC.mean()), "ICT": tvalue(done.IC),
        "SpreadPerMonth": float((done.Top5 - done.Bottom5).mean()), "SpreadT": tvalue(done.Top5 - done.Bottom5),
        "MaxDrawdownTop5": float((eq / eq.cummax() - 1).min()),
        "MaxDrawdownQQQ": float(((1 + done.QQQ).cumprod() / (1 + done.QQQ).cumprod().cummax() - 1).min())}


def random_check(months, closes, seed=0, draws=RANDOM_DRAWS):
    """How often picking 5 of the same 20 at random did at least as well as the AI."""
    done = months.loc[~months.Open]
    if not len(done):
        return np.nan
    rets = [(closes.loc[pd.Timestamp(r.Exit), PICK_UNIVERSE] / closes.loc[pd.Timestamp(r.Entry), PICK_UNIVERSE] - 1).to_numpy()
            for r in done.itertuples()]
    rng = np.random.default_rng(seed)
    total = np.ones(draws)
    for r in rets:
        ok = np.flatnonzero(np.isfinite(r))
        total *= 1 + np.array([r[rng.choice(ok, TOP_N, replace=False)].mean() for _ in range(draws)])
    return float(100 * (total - 1 >= (1 + done.Top5).prod() - 1).mean())


def verdict(s):
    n = s.get("Months", 0)
    if n == 0:
        return "아직 채점이 끝난 달이 없습니다. 첫 기록 뒤 한 달이 지나면 채점이 시작되며, 최소 1년은 쌓여야 의미가 생깁니다."
    if n < 6:
        return f"아직 {n}개월뿐이라 판단하기 이릅니다. 최소 1년은 쌓여야 의미가 생깁니다."
    t = s["ExcessT"]
    if t >= 2:
        return f"나스닥보다 높은 성과가 운일 가능성은 낮습니다 (t값 {t:.1f}, {n}개월)."
    if t <= -2:
        return f"나스닥보다 분명히 나빴습니다 (t값 {t:.1f}, {n}개월)."
    return f"아직 운과 구별할 수 없습니다 (t값 {t:.1f}, 2 이상이어야 '운이 아니다'라고 말할 수 있음, {n}개월)."


def load_universe_prices(start, offline=False, demo=False):
    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "data").mkdir()
        return base.load_prices(base.Config(tickers=tuple(PICK_UNIVERSE), start=start, offline=offline, demo=demo, output=tmp))


def closes_frame(prices, calendar):
    return pd.DataFrame({t: prices[t].Close.reindex(calendar) for t in PICK_UNIVERSE + ["QQQ", "SPY"]})


def simulate(prices, usable, cols, calendar, start=SIM_START):
    """The same rule replayed month by month from `start`, each month seeing only its own past."""
    me = calendar.to_series().groupby(calendar.to_period("M")).max()
    rows = []
    for d in me:
        if d < pd.Timestamp(start) or d == calendar[-1]:
            continue
        r = rank_day(usable, cols, calendar, d)
        if len(r):
            rows.append(decision_rows(r, d, "simulated"))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def load_or_refresh_sim(prices, usable, cols, calendar, data_dir):
    path, meta_path = data_dir / "picks_simulated.csv", data_dir / "picks_simulated_meta.json"
    month = str(calendar[-1].to_period("M"))
    if path.exists() and meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("version") == PICKS_VERSION and meta.get("month") == month:
            return pd.read_csv(path)
    sim = simulate(prices, usable, cols, calendar)
    sim.to_csv(path, index=False, encoding="utf-8-sig")
    meta_path.write_text(json.dumps({"version": PICKS_VERSION, "month": month,
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds")}, indent=2), encoding="utf-8")
    return sim


def decision_reasons(usable, cols, calendar, log, data_dir):
    """Top-5 reasons behind the latest recorded ranking, rebuilt as of its decision day.

    The models are refit exactly as on the decision day (same data cut-off, fixed seeds), so
    the chances match the record. Computed once per month and kept in picks_reasons.csv.
    """
    path = data_dir / "picks_reasons.csv"
    month = str(log.HoldMonth.max())
    if "Version" in log and set(log.loc[log.HoldMonth.astype(str) == month, "Version"]) != {PICKS_VERSION}:
        return pd.DataFrame()  # recorded by older models: today's models cannot explain that ranking
    if path.exists():
        old = pd.read_csv(path)
        if len(old) and str(old.HoldMonth.iloc[0]) == month:
            return old
    day = pd.Timestamp(log.loc[log.HoldMonth.astype(str) == month, "DecisionDate"].iloc[0])
    i = calendar.get_loc(day)
    train = usable.loc[(usable.Date >= calendar[max(0, i - dr.TRAIN_SESSIONS)])
        & (usable.TargetDate <= day) & usable.ActualReturn.notna()]
    test = usable.loc[usable.Date == day]
    if test.empty or train.Up.nunique() < 2:
        return pd.DataFrame()
    why = dr.explain(dr.fit_models(train, cols), train, test, cols)
    why.insert(0, "DecisionDate", day.strftime("%Y-%m-%d"))
    why.insert(0, "HoldMonth", month)
    why.to_csv(path, index=False, encoding="utf-8-sig")
    return why


def run_picks(data_dir, start="2006-01-01", live=True, recorded_at=None, prices=None, offline=False):
    import prob_US  # shared append-only helper
    prices = prices or load_universe_prices(start, offline=offline)
    calendar = prices["SPY"].index
    closes = closes_frame(prices, calendar)
    usable, _, cols = dr.horizon_panel(prices, PICK_UNIVERSE, H)
    day = calendar[-1]
    today = rank_day(usable, cols, calendar, day, train_through=day)
    log_path = data_dir / "picks_live_log.csv"
    log = pd.read_csv(log_path) if log_path.exists() else pd.DataFrame()
    if live and len(today) and should_decide(day, log):
        log = prob_US.append_only(log_path, decision_rows(today, day, recorded_at), PICK_KEY)
    current = log.loc[log.Version == PICKS_VERSION] if len(log) and "Version" in log else log
    live_months = score_months(current, closes, calendar) if len(current) else pd.DataFrame()
    if len(log):
        decision_reasons(usable, cols, calendar, log, data_dir)
    sim = load_or_refresh_sim(prices, usable, cols, calendar, data_dir)
    sim_months = score_months(sim, closes, calendar, simulated=True)
    out = {"today": today, "day": day, "log": log, "live": live_months, "live_sum": summary(live_months),
           "sim": sim_months, "sim_sum": summary(sim_months), "sim_random": random_check(sim_months, closes)}
    for name in ["live", "sim"]:
        if len(out[name]):
            out[name].to_csv(data_dir / f"picks_{name}_months.csv", index=False, encoding="utf-8-sig")
    (data_dir / "picks_summary.json").write_text(json.dumps({"version": PICKS_VERSION, "live": out["live_sum"],
        "simulated": out["sim_sum"], "simulated_random_beat_pct": out["sim_random"]}, indent=2, default=str), encoding="utf-8")
    return out


def _pct(x, signed=True):
    return "—" if x is None or not np.isfinite(x) else (f"{100 * x:+.1f}%" if signed else f"{100 * x:.1f}%")


def _months_table(m, table):
    if not len(m):
        return "<p>아직 기록이 없습니다.</p>"
    t = pd.DataFrame({"보유 월": m.HoldMonth.astype(str) + np.where(m.Open, " (진행 중)", ""),
        "매수일": m.Entry.astype(str), "AI가 고른 5개": m.Picks,
        "AI 5개": m.Top5.map(_pct), "나스닥100": m.QQQ.map(_pct), "S&P 500": m.SPY.map(_pct),
        "20개 평균": m.All20.map(_pct), "AI 하위 5개": m.Bottom5.map(_pct),
        "순위 정확도(IC)": m.IC.map(lambda x: "—" if not np.isfinite(x) else f"{x:+.2f}"),
        "나스닥 이김": np.where(m.Open, "—", np.where(m.Top5 > m.QQQ, "○", "×"))})
    return f'<div class="scroll">{table(t.iloc[::-1])}</div>'


def _cards(s):
    if not s.get("Months"):
        return ""
    def card(label, value, note):
        return f'<div class="card"><span>{label}</span><strong>{value}</strong><small>{note}</small></div>'
    return '<div class="cards5">' + "".join([
        card("AI 5개 누적", _pct(s["Top5"]), f'나스닥 {_pct(s["QQQ"])} · S&amp;P {_pct(s["SPY"])}'),
        card("나스닥 이긴 달", f'{s["BeatQQQPct"]:.0f}%', f'{s["Months"]}개월 중'),
        card("월평균 초과수익", _pct(s["ExcessPerMonth"]), f'나스닥 대비 · t값 {s["ExcessT"]:.1f}' if np.isfinite(s["ExcessT"]) else "나스닥 대비"),
        card("순위 정확도(IC)", f'{s["IC"]:+.2f}' if np.isfinite(s["IC"]) else "—", f't값 {s["ICT"]:.1f} · 0.05 이상이면 쓸 만함' if np.isfinite(s["ICT"]) else "0.05 이상이면 쓸 만함"),
        card("최대 하락", _pct(s["MaxDrawdownTop5"]), f'나스닥 {_pct(s["MaxDrawdownQQQ"])} (월말 기준)'),
    ]) + "</div>"


def picks_section(p, table):
    if p is None or not len(p["today"]):
        return ""
    t = p["today"]
    now = pd.DataFrame({"순위": t.Rank, "종목": t.Ticker, "1달 뒤 오를 확률(AI)": (100 * t.ProbUp).round(0).astype(int).astype(str) + "%",
        "구분": t.Group.map({"Top": "★ AI 5개", "Bottom": "하위 5개", "Middle": ""})})
    log = p["log"]
    if len(log):
        last = log.loc[log.HoldMonth == log.HoldMonth.max()]
        rec = (f'<p><b>{last.HoldMonth.iloc[0]} 보유분 기록</b> — 결정일 {last.DecisionDate.iloc[0]}, 기록 시각 {last.RecordedAtUTC.iloc[0]} (UTC): '
               f'<b>{", ".join(last.loc[last.Group == "Top"].Ticker)}</b>. 매수는 기록 다음 거래일 종가에 한 것으로 계산합니다.</p>')
    else:
        rec = "<p>이번 달 결정은 월말 마지막 거래일 종가 뒤에 기록됩니다.</p>"
    ls, ss = p["live_sum"], p["sim_sum"]
    rnd = p["sim_random"]
    sim_note = (f"같은 20종목에서 무작위로 5개를 {RANDOM_DRAWS:,}번 골라봤을 때 AI 이상 벌었던 경우: <b>{rnd:.1f}%</b>. "
                "이 비율이 5% 미만이어야 '운으로는 잘 안 나오는 성과'라고 볼 수 있습니다." if np.isfinite(rnd) else "")
    return f'''<section id="picks"><h2>AI 월간 5종목 — 미리 공개하고 나스닥과 겨루기</h2>
<p>매달 말 AI가 시가총액 상위 20개 미국 기업 중 <b>1달 뒤 오를 확률이 가장 높은 5개</b>를 고르고, <b>사기 전에 이 페이지와 기록 파일에 먼저 남깁니다.</b>
한 달 뒤 나스닥100·S&amp;P 500과 비교해 채점합니다. 기록은 고치지 않으며, 규칙을 바꾸면 새 버전으로 처음부터 다시 셉니다 (현재 {PICKS_VERSION}).</p>
<p class="note">AI 실험 기록이며 투자 권유가 아닙니다.</p>
<h3>실시간 기록 (미리 공개한 것만)</h3>
<div class="note" style="border-left:4px solid #2d6cdf;padding:.6em 1em;background:#eef4fd;margin:1em 0"><p><b>판정:</b> {verdict(ls)}</p></div>
{_cards(ls)}
{rec}
{_months_table(p["live"], table)}
<h3>지금 AI 순위 ({p["day"].date()} 종가 기준)</h3><p>오늘 종가까지의 정보로 계산한 순위입니다. 월말 순위만 기록·채점합니다.</p>
<details><summary>20개 전체 순위 보기</summary><div class="scroll">{table(now)}</div></details>
<h3>참고: 기록 시작 전 시뮬레이션 (2025-01~)</h3>
<p>같은 규칙을 2025년 1월부터 매달 그 시점 정보만으로 다시 계산한 결과입니다. 미리 공개한 기록이 아니므로 <b>참고용</b>입니다.
종목 명단은 2024년 말 기준이라 결과를 보고 고른 명단은 아닙니다.</p>
<div class="note" style="border-left:4px solid #c0392b;padding:.6em 1em;background:#fdf2f0;margin:1em 0"><p><b>판정:</b> {verdict(ss)} {sim_note}
이전 모델(v1)로 같은 규칙을 다른 20종목·2012~2024년에 적용했을 때는 이긴 해와 진 해가 반반이었습니다. 그래서 실력이라고 말하려면 위의 실시간 기록이 쌓여야 합니다.</p></div>
{_cards(ss)}
<details><summary>월별 시뮬레이션 기록</summary>{_months_table(p["sim"], table)}</details>
<h3>규칙 ({PICKS_VERSION})</h3><ol>
<li>대상: 2024-12-31 시가총액 상위 20개 미국 기업 ({", ".join(PICK_UNIVERSE)}).</li>
<li>순위: 위 'AI 오름·내림 예측'의 3개 모델(그래디언트 부스팅·랜덤 포레스트·Dense-LSTM) 평균으로 계산한 1달 뒤 오를 확률.</li>
<li>버전: picks-v1(2026년 12월, 로지스틱 포함 모델)의 기록은 파일에 그대로 두고, 성적은 {PICKS_VERSION}부터 새로 셉니다.</li>
<li>매수: 상위 5개를 같은 금액씩, 기록한 다음 거래일 종가에 삽니다.</li>
<li>매도: 다음 달 결정 후 다음 거래일 종가에 모두 정리하고 새 5개로 바꿉니다 (계속 뽑힌 종목은 유지와 같음).</li>
<li>채점: 배당 제외 종가 기준, 수수료 미포함. 순위 정확도(IC)는 AI 순서와 실제 수익 순서가 얼마나 같은지(-1~+1)입니다.</li>
<li>t값: 결과가 운일 가능성을 봅니다. 2 이상이면 운이 아닐 가능성이 높다고 봅니다.</li></ol>
</section>'''
