"""Calibrated price ranges: how far each US stock may move in one week or one month.

Run: python range_US.py            (real Yahoo prices)
     python range_US.py --demo     (synthetic prices, pipeline check only)

Instead of a single price target, each forecast is a range that should contain the
future price a stated share of the time (50% and 90%). Two methods are compared:

  Fixed      - the stock's usual move size over the past four years (constant width)
  VolScaled  - the width follows volatility: a blend of the last few weeks and the
               long-run level, because turbulence and calm both tend to fade within a
               month. The blend weight is chosen at each date from past outcomes only.
  Guarded    - the published range: the wider of the two at each edge. It widens in
               turbulent markets but never goes narrower than the stock's usual move,
               because calm stretches still end in earnings surprises and shocks.

A range is honest when its coverage matches its level; between two honest ranges the
narrower one is more useful. Every forecast uses only outcomes known at the time.
Live forecasts are appended to data/range_live_log.csv and never rewritten, so the
public record cannot be adjusted after the fact.
"""
from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd

import daily_US as base

LOG = logging.getLogger("range_forecast")
# 20 large US stocks: the original project list, with GOOG (same company as GOOGL) swapped for COST.
RANGE_TICKERS = "AAPL,MSFT,AMZN,NVDA,GOOGL,META,BRK-B,TSLA,JPM,AVGO,ADBE,NFLX,CRM,AMD,SMCI,NOW,ASML,MSCI,CDNS,COST"
HORIZONS = {"1W": 5, "1M": 21}
HORIZON_KO = {"1W": "1주", "1M": "1달"}
LEVELS = (0.5, 0.9)
METHODS = ("Fixed", "VolScaled", "Guarded")
PRIMARY = "Guarded"
MODEL_VERSION = "range-v1"
BLEND_WEIGHTS = (0, 0.25, 0.5, 0.75, 1)  # weight on recent volatility
LIVE_KEY = ["ForecastDate", "Ticker", "Horizon", "Level"]


@dataclass
class RangeConfig:
    tickers: tuple[str, ...] = tuple(RANGE_TICKERS.split(","))
    start: str = "2006-01-01"  # long history for 6- and 12-month probabilities
    backtest_sessions: int = 756
    calibration_sessions: int = 1008
    min_calibration: int = 250
    vol_halflife: int = 20
    long_halflife: int = 250
    chart_sessions: int = 250
    demo: bool = False
    offline: bool = False
    output: str = "output"


def quantile_levels(levels=LEVELS):
    """Lower/upper tail probabilities, e.g. 90% -> 5% and 95%."""
    return {level: ((1 - level) / 2, 1 - (1 - level) / 2) for level in levels}


def daily_volatility(close, halflife=20):
    """Exponentially weighted std of daily log returns, known at that day's close."""
    log_return = np.log(close).diff()
    return log_return.ewm(halflife=halflife, min_periods=min(2 * halflife, 126)).std()


def build_samples(prices, tickers, halflife=20, horizons=HORIZONS, long_halflife=250):
    """One row per (date, ticker, horizon): today's close, recent and long-run volatility, future move."""
    calendar = prices["SPY"].index
    frames = []
    for ticker in tickers:
        close = prices[ticker].Close.reindex(calendar)
        sigma = daily_volatility(close, halflife)
        sigma_long = daily_volatility(close, long_halflife)
        for name, h in horizons.items():
            frames.append(pd.DataFrame({
                "Date": calendar, "Ticker": ticker, "Horizon": name, "H": h,
                "Close": close.to_numpy(), "Sigma": sigma.to_numpy() * np.sqrt(h),
                "SigmaLong": sigma_long.to_numpy() * np.sqrt(h),
                "LogReturn": np.log(close.shift(-h) / close).to_numpy(),
                "TargetDate": pd.Series(calendar).shift(-h).to_numpy(),
            }))
    samples = pd.concat(frames, ignore_index=True)
    ok = np.isfinite(samples.Close) & np.isfinite(samples.Sigma) & np.isfinite(samples.SigmaLong)
    samples = samples.loc[ok & (samples.Sigma > 0) & (samples.SigmaLong > 0)].copy()
    return samples.reset_index(drop=True), calendar


def blended_sigma(recent, long_run, w):
    return np.sqrt(w * np.square(recent) + (1 - w) * np.square(long_run))


def interval_score(low, high, actual, level):
    alpha = 1 - level
    return (high - low) + 2 / alpha * (np.maximum(low - actual, 0) + np.maximum(actual - high, 0))


def choose_blend(lr, recent, long_run, tails, probs):
    """Pick the recent-volatility weight with the best interval score on known outcomes."""
    best = None
    for w in BLEND_WEIGHTS:
        sig = blended_sigma(recent, long_run, w)
        q = dict(zip(probs, np.quantile(lr / sig, probs)))
        total = sum(interval_score(q[lo] * sig, q[hi] * sig, lr, level).mean() for level, (lo, hi) in tails.items())
        if best is None or total < best[0] - 1e-12:
            best = (total, w, q)
    return best[1], best[2]


def walk_forward_ranges(samples, calendar, cfg):
    """Daily out-of-sample ranges. Calibration uses only outcomes matured before the date."""
    tails = quantile_levels()
    probs = sorted({p for pair in tails.values() for p in pair})
    out = []
    for name in HORIZONS:
        s = samples.loc[samples.Horizon == name]
        dates, targets = s.Date.to_numpy(), s.TargetDate.to_numpy()
        tick, lr = s.Ticker.to_numpy(), s.LogReturn.to_numpy()
        recent, long_run = s.Sigma.to_numpy(), s.SigmaLong.to_numpy()
        known_outcome = np.isfinite(lr)
        for d in calendar[-cfg.backtest_sessions:]:
            i = calendar.get_loc(d)
            window_start = calendar[max(0, i - cfg.calibration_sessions)]
            calib = known_outcome & (targets < np.datetime64(d)) & (dates >= np.datetime64(window_start))
            today = s.loc[s.Date == d]
            if today.empty or calib.sum() < cfg.min_calibration:
                continue
            w, zq = choose_blend(lr[calib], recent[calib], long_run[calib], tails, probs)
            for row in today.itertuples():
                own = calib & (tick == row.Ticker)
                if own.sum() < cfg.min_calibration // 2:
                    continue
                fq = dict(zip(probs, np.quantile(lr[own], probs)))
                vol = float(blended_sigma(row.Sigma, row.SigmaLong, w))
                for level, (lo, hi) in tails.items():
                    bands = {"Fixed": (fq[lo], fq[hi]), "VolScaled": (zq[lo] * vol, zq[hi] * vol)}
                    bands["Guarded"] = (min(bands["Fixed"][0], bands["VolScaled"][0]), max(bands["Fixed"][1], bands["VolScaled"][1]))
                    for method, (low, high) in bands.items():
                        out.append({"Date": d, "Ticker": row.Ticker, "Horizon": name, "H": row.H,
                            "Method": method, "Level": level, "Close": row.Close, "Sigma": row.Sigma, "VolWeight": w,
                            "Low": row.Close * np.exp(low), "High": row.Close * np.exp(high),
                            "TargetDate": row.TargetDate, "LogReturn": row.LogReturn})
    if not out:
        raise ValueError("No range forecasts. Check data length versus calibration settings.")
    r = pd.DataFrame(out)
    r["ActualPrice"] = r.Close * np.exp(r.LogReturn)
    r["Status"] = np.where(np.isfinite(r.ActualPrice), "Evaluated", "Pending")
    r["Covered"] = pd.array(np.where(r.Status == "Evaluated", (r.ActualPrice >= r.Low) & (r.ActualPrice <= r.High), None), dtype="boolean")
    r["HalfWidthPct"] = 100 * (r.High - r.Low) / (2 * r.Close)
    alpha = 1 - r.Level
    miss = np.maximum(r.Low - r.ActualPrice, 0) + np.maximum(r.ActualPrice - r.High, 0)
    r["IntervalScorePct"] = 100 * ((r.High - r.Low) + 2 / alpha * miss) / r.Close
    return r.drop(columns=["LogReturn"])


def add_calm_label(ranges):
    """Tercile of each stock's own volatility over the test period: calm / normal / turbulent."""
    ranges = ranges.copy()
    ranges["Market"] = ranges.groupby(["Ticker", "Horizon"]).Sigma.transform(
        lambda x: pd.qcut(x.rank(method="first"), 3, labels=["잔잔", "보통", "불안"]).astype(str))
    return ranges


def score(ranges, by):
    e = ranges.loc[ranges.Status == "Evaluated"]
    g = e.groupby(by, observed=True)
    table = pd.DataFrame({"Samples": g.size(), "CoveragePct": 100 * g.Covered.mean().astype(float),
        "AvgHalfWidthPct": g.HalfWidthPct.mean(), "IntervalScorePct": g.IntervalScorePct.mean()}).reset_index()
    table["TargetPct"] = 100 * table.Level
    table["CoverageGapPct"] = table.CoveragePct - table.TargetPct
    return table


def update_live_log(path, latest, recorded_at):
    """Append today's forecasts. Existing rows are never changed or removed."""
    new = latest[["Date", "Ticker", "Horizon", "H", "Level", "Close", "Low", "High"]].rename(columns={"Date": "ForecastDate"}).copy()
    new["ForecastDate"] = pd.to_datetime(new.ForecastDate).dt.strftime("%Y-%m-%d")
    new["RecordedAtUTC"], new["ModelVersion"] = recorded_at, MODEL_VERSION
    if path.exists():
        old = pd.read_csv(path, dtype={"ForecastDate": str})
        seen = set(map(tuple, old[LIVE_KEY].astype(str).to_numpy()))
        fresh = new.loc[[tuple(map(str, k)) not in seen for k in new[LIVE_KEY].to_numpy()]]
        log = pd.concat([old, fresh], ignore_index=True)
    else:
        log = new.reset_index(drop=True)
    log.to_csv(path, index=False, encoding="utf-8-sig")
    return log


def evaluate_live_log(log, prices, calendar):
    """Score logged forecasts whose horizon has passed, against the actual later close."""
    log = log.copy()
    actual, target = [], []
    for row in log.itertuples():
        d = pd.Timestamp(row.ForecastDate)
        if d not in calendar or row.Ticker not in prices:
            actual.append(np.nan); target.append(pd.NaT); continue
        pos = calendar.get_loc(d) + int(row.H)
        if pos >= len(calendar):
            actual.append(np.nan); target.append(pd.NaT); continue
        target.append(calendar[pos])
        actual.append(float(prices[row.Ticker].Close.reindex(calendar).iloc[pos]))
    log["TargetDate"], log["ActualPrice"] = target, actual
    log["Covered"] = pd.array(np.where(np.isfinite(log.ActualPrice), (log.ActualPrice >= log.Low) & (log.ActualPrice <= log.High), None), dtype="boolean")
    return log


def latest_table(latest, samples):
    """Today's ranges plus how today's volatility compares to the stock's usual level."""
    rows = []
    vs = latest.loc[latest.Method == PRIMARY]
    for ticker, g in vs.groupby("Ticker", sort=False):
        hist = samples.loc[(samples.Ticker == ticker) & (samples.Horizon == "1M"), "Sigma"]
        today = g.loc[g.Horizon == "1M", "Sigma"].iloc[0]
        row = {"종목": ticker, "현재가": g.Close.iloc[0], "변동성(평소=1.0)": today / hist.median()}
        for name in HORIZONS:
            for level in LEVELS:
                x = g.loc[(g.Horizon == name) & (g.Level == level)].iloc[0]
                row[f"{HORIZON_KO[name]} {int(level * 100)}%"] = f"${x.Low:,.2f} ~ ${x.High:,.2f}"
        rows.append(row)
    return pd.DataFrame(rows)


def create_charts(ranges, prices, cfg, folder):
    plt = base.setup_plots()
    folder.mkdir(exist_ok=True)
    suffix = " | SYNTHETIC DEMO" if cfg.demo else ""
    colors = {"Fixed": "#94a3b8", "VolScaled": "#f59e0b", "Guarded": "#2563eb"}
    e = ranges.loc[(ranges.Status == "Evaluated") & (ranges.Horizon == "1M") & (ranges.Level == 0.9)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 5), layout="constrained")
    fig.suptitle(f"1-MONTH 90% RANGE: DOES IT HOLD?{suffix}", fontsize=14)
    for method, g in e.groupby("Method"):
        daily = g.groupby("Date").agg(cov=("Covered", lambda x: x.astype(float).mean()), width=("HalfWidthPct", "mean"))
        axes[0].plot(daily.index, daily["cov"].rolling(63, min_periods=21).mean() * 100, label=method, color=colors[method])
        axes[1].plot(daily.index, daily.width, label=method, color=colors[method])
    axes[0].axhline(90, color="#dc2626", ls="--", label="target 90%")
    axes[0].set(ylim=(50, 101), title="Share of prices inside the range (63-session rolling)", ylabel="%")
    axes[1].set(title="Range half-width (+/- % of price)", ylabel="%")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.tick_params(axis="x", rotation=20)
    fig.savefig(folder / "range_dashboard.png")
    plt.close(fig)
    calendar = prices["SPY"].index
    for ticker in cfg.tickers:
        stock = prices[ticker].Close.reindex(calendar).tail(cfg.chart_sessions)
        g = ranges.loc[(ranges.Ticker == ticker) & (ranges.Method == PRIMARY) & (ranges.Horizon == "1M")]
        fig, ax = plt.subplots(figsize=(14, 6), layout="constrained")
        fig.suptitle(f"{ticker} | 1-MONTH RANGES (shown on their outcome dates){suffix}", fontsize=14)
        for level, alpha in [(0.9, 0.18), (0.5, 0.35)]:
            band = g.loc[(g.Level == level) & (g.Status == "Evaluated") & (g.TargetDate >= stock.index.min())].sort_values("TargetDate")
            ax.fill_between(band.TargetDate, band.Low, band.High, color="#2563eb", alpha=alpha, lw=0, label=f"{int(level * 100)}% range")
        ax.plot(stock.index, stock, color="#0f172a", lw=1.8, label="Actual close")
        last = g.loc[g.Date == g.Date.max()]
        end = pd.bdate_range(last.Date.iloc[0], periods=22)[-1]  # approximate: ignores market holidays
        for level, alpha in [(0.9, 0.18), (0.5, 0.35)]:
            x = last.loc[last.Level == level].iloc[0]
            ax.fill_between([x.Date, end], [x.Close, x.Low], [x.Close, x.High], color="#16a34a", alpha=alpha, lw=0)
        ax.plot([], [], color="#16a34a", lw=6, alpha=.3, label="Latest forecast (next ~21 sessions)")
        ax.set(ylabel="Adjusted price ($)")
        ax.legend(loc="upper left", fontsize=8)
        fig.savefig(folder / f"{ticker.replace('^', 'index_')}_range.png")
        plt.close(fig)


def write_report(latest_tab, overall, regime, live, ranges, cfg, root, prob=None, direction=None, picks=None):
    def table(frame):
        return frame.to_html(index=False, border=0, float_format=lambda x: f"{x:,.2f}", na_rep="—", escape=True)
    as_of = ranges.Date.max().date()
    rename = {"Method": "방법", "Horizon": "기간", "Level": "목표", "Samples": "건수", "CoveragePct": "실제 포함률(%)",
        "AvgHalfWidthPct": "평균 범위(±%)", "IntervalScorePct": "종합 점수(낮을수록 좋음)", "Market": "시장 상황"}
    def tidy(frame):
        f = frame.drop(columns=["TargetPct", "CoverageGapPct"], errors="ignore").copy()
        f["Horizon"] = f.Horizon.map(HORIZON_KO)
        f["Level"] = (f.Level * 100).astype(int).astype(str) + "%"
        return f.rename(columns=rename)
    vs90 = overall.loc[(overall.Method == PRIMARY) & (overall.Horizon == "1M") & (overall.Level == 0.9)].iloc[0]
    fx90 = overall.loc[(overall.Method == "Fixed") & (overall.Horizon == "1M") & (overall.Level == 0.9)].iloc[0]
    turbulent = regime.loc[(regime.Horizon == "1M") & (regime.Level == 0.9) & (regime.Market == "불안")].set_index("Method").CoveragePct
    calm = regime.loc[(regime.Horizon == "1M") & (regime.Level == 0.9) & (regime.Market == "잔잔")].set_index("Method").CoveragePct
    matured = live.loc[live.Covered.notna()]
    if len(matured):
        live_rows = matured.groupby(["Horizon", "Level"]).agg(건수=("Covered", "size"), 포함률=("Covered", lambda x: 100 * x.astype(float).mean())).reset_index()
        live_rows["Horizon"] = live_rows.Horizon.map(HORIZON_KO)
        live_rows["Level"] = (live_rows.Level * 100).astype(int).astype(str) + "%"
        live_html = table(live_rows.rename(columns={"Horizon": "기간", "Level": "목표", "포함률": "실제 포함률(%)"}))
    else:
        live_html = "<p>아직 기간이 끝난 실시간 예측이 없습니다. 1주 범위는 약 1주 뒤부터 채점됩니다.</p>"
    live_start = live.ForecastDate.min() if len(live) else "—"
    demo = '<div class="warning">합성 데이터로 만든 실행 예제입니다. 실제 주식 성과가 아닙니다.</div>' if cfg.demo else ""
    prob_html = ""
    if prob is not None:
        import prob_US
        prob_html = prob_US.prob_section(prob, table)
    direction_html = ""
    if direction is not None:
        import direction_US
        direction_html = direction_US.direction_section(direction, table)
    picks_html = ""
    if picks is not None:
        import picks_US
        picks_html = picks_US.picks_section(picks, table)
    charts = "".join(f'<details><summary>{escape(t)} — 1달 범위와 실제 가격</summary><img loading="lazy" src="charts/{escape(t)}_range.png"></details>' for t in cfg.tickers)
    html = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>미국 주식 AI 예측 · 검증 기록</title><style>
body{{margin:0;background:#f3f6fb;color:#17243b;font-family:Segoe UI,Malgun Gothic,sans-serif;line-height:1.65}}main{{max-width:1180px;margin:auto;padding:36px 24px}}h1{{font-size:34px;margin:4px 0}}h2{{margin-top:36px}}.muted,small{{color:#64748b}}.cards{{display:grid;grid-template-columns:repeat(3,1fr);gap:14px;margin:24px 0}}.card,section,details{{background:white;border:1px solid #dfe7f2;border-radius:14px;padding:20px;margin-bottom:14px}}.card strong{{display:block;font-size:34px;color:#2563eb}}img{{width:100%;border-radius:12px}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}th,td{{padding:9px 12px;text-align:right;border-bottom:1px solid #e2e8f0}}th{{background:#eff4fc}}td:first-child,th:first-child{{text-align:left}}.warning{{background:#fff2cf;padding:16px;border-radius:12px}}summary{{cursor:pointer;font-weight:600}}.cards4{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:18px 0}}.cards5{{display:grid;grid-template-columns:repeat(5,1fr);gap:12px;margin:18px 0}}.cards5 strong{{font-size:28px}}h3{{margin-top:28px}}@media(max-width:800px){{.cards,.cards4,.cards5{{grid-template-columns:1fr}}main{{padding:20px 12px}}}}</style>
<main><p class="muted">미국 주식 20종목 · AI 오름·내림 예측 · 가격 범위 · 기준일 {as_of}</p><h1>AI는 얼마나 맞혔을까?</h1>
<p><a href="app/" style="display:inline-block;background:#257de0;color:#fff;padding:8px 16px;border-radius:10px;text-decoration:none;font-weight:600">앱으로 간단히 보기 →</a></p>
<p>이 페이지는 AI의 <b>오름·내림 예측</b>, <b>가격 범위</b>, <b>크게 오르거나 내릴 확률</b>을 보여주고, 모든 예측을 매일 미리 기록해 실제 결과로 채점합니다. 맞은 것과 틀린 것을 모두 공개합니다. <b>50% 범위</b>는 절반 확률로, <b>90% 범위</b>는 열에 아홉 번 실제 가격이 들어오도록 만든 범위입니다. 범위가 좁을수록 지금 그 종목이 덜 흔들린다는 뜻입니다.</p>{demo}
{picks_html}
{direction_html}
<h2>가격 범위 — 얼마나 흔들릴까?</h2>
<div class="cards"><div class="card"><span>1달 90% 범위, 실제 포함률</span><strong>{vs90.CoveragePct:.1f}%</strong><small>지난 {cfg.backtest_sessions}거래일 검증 · {int(vs90.Samples):,}건</small></div>
<div class="card"><span>잔잔·불안한 시기에도 지켜졌나</span><strong>{calm.get(PRIMARY, np.nan):.1f}% · {turbulent.get(PRIMARY, np.nan):.1f}%</strong><small>1달 90% 범위, 잔잔한 시기 · 불안한 시기 포함률</small></div>
<div class="card"><span>실시간 기록</span><strong>{len(live):,}건</strong><small>{escape(str(live_start))}부터 매일 기록, 기록 후 수정 불가</small></div></div>
<section><h2>오늘의 범위</h2><p>변동성이 1.0보다 크면 평소보다 많이 흔들리는 시기이고, 범위도 그만큼 넓어집니다. 날짜는 거래일 기준이며 배당은 포함하지 않습니다.</p><div class="scroll">{table(latest_tab)}</div></section>
{prob_html}
<section><h2>성적표 — 약속한 비율만큼 들어왔나?</h2><p>'실제 포함률'이 목표(50%·90%)에 가까울수록 정직한 범위입니다. 포함률이 같다면 '평균 범위'가 좁은 쪽이 더 쓸모 있습니다. 종합 점수는 범위 폭과 빗나간 정도를 함께 따진 값입니다.</p><ul><li><b>Fixed (고정 폭)</b>: 그 종목이 평소 움직이는 폭을 늘 같은 크기로 씁니다. 비교 기준입니다.</li><li><b>VolScaled (변동성 반영)</b>: 지금의 흔들림에 맞춰 폭을 넓히고 좁힙니다. 평균 폭은 가장 좁지만, 잔잔해 보이는 시기에 범위를 너무 좁혀 약속을 자주 어깁니다.</li><li><b>Guarded (공개 범위)</b>: 두 범위 중 더 넓은 쪽을 씁니다. 불안할 때는 넓히되, 잔잔해 보여도 평소 폭보다 좁히지 않습니다. 이 페이지의 모든 예측은 이 방식입니다.</li></ul><p>1달 90% 기준 평균 범위는 공개 범위 ±{vs90.AvgHalfWidthPct:.1f}%, 고정 폭 ±{fx90.AvgHalfWidthPct:.1f}%입니다.</p><div class="scroll">{table(tidy(overall))}</div></section>
<section><h2>시장 상황별 성적</h2><p>종목마다 변동성을 세 구간(잔잔·보통·불안)으로 나눴습니다. 범위가 쓸모 있으려면 불안한 시기에도 약속한 비율을 지켜야 합니다.</p><div class="scroll">{table(tidy(regime.loc[regime.Level == 0.9]))}</div></section>
<img src="charts/range_dashboard.png" alt="1달 90% 범위의 포함률과 폭 추이">
<section><h2>실시간 기록</h2><p>위 성적표는 과거 데이터로 다시 계산한 검증입니다. 아래는 실제로 그날 미리 기록해 둔 예측만 채점한 결과입니다. 기록은 <code>data/range_live_log.csv</code>에 쌓이고, 저장소 커밋 이력으로 날짜를 확인할 수 있습니다.</p>{live_html}</section>
<h2>종목별 그래프</h2>{charts}
<section><h2>한계</h2><p>과거에 지켜진 비율이 앞으로도 지켜진다는 보장은 없습니다. 실적 발표나 갑작스러운 사건이 있으면 범위를 벗어날 수 있으며, 90% 범위라도 열 번 중 한 번은 벗어나는 것이 정상입니다. 투자 권유가 아니라 위험 크기를 가늠하는 참고 자료입니다.</p></section>
</main></html>'''
    (root / "index.html").write_text(html, encoding="utf-8")


def run(cfg):
    root = Path(cfg.output)
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    loader = base.Config(tickers=cfg.tickers, start=cfg.start, demo=cfg.demo, offline=cfg.offline, output=cfg.output)
    prices = base.load_prices(loader)
    common = min(prices[t].dropna(subset=["Close"]).index.max() for t in [*cfg.tickers, "SPY"])
    prices = {t: f.loc[:common] for t, f in prices.items()}
    samples, calendar = build_samples(prices, cfg.tickers, cfg.vol_halflife, long_halflife=cfg.long_halflife)
    ranges = add_calm_label(walk_forward_ranges(samples, calendar, cfg))
    overall = score(ranges, ["Method", "Horizon", "Level"])
    regime = score(ranges, ["Method", "Horizon", "Level", "Market"])
    by_ticker = score(ranges, ["Method", "Horizon", "Level", "Ticker"])
    latest = ranges.loc[ranges.Date == ranges.Date.max()]
    live_path = data / "range_live_log.csv"
    if cfg.demo:
        live = pd.DataFrame(columns=LIVE_KEY + ["H", "Close", "Low", "High", "Covered"])
    else:
        recorded = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        live = evaluate_live_log(update_live_log(live_path, latest.loc[latest.Method == PRIMARY], recorded), prices, calendar)
        live.to_csv(data / "range_live_scored.csv", index=False, encoding="utf-8-sig")
    latest_tab = latest_table(latest, samples)
    import prob_US  # imported here: prob_US reuses this module's volatility helpers
    prob = prob_US.run_probabilities(prices, cfg.tickers, data, live=not cfg.demo,
        recorded_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        check_start="2013-01-01" if not cfg.demo else str(calendar[len(calendar) // 2].date()))
    for name, frame in {"range_backtest": ranges, "range_scores": overall, "range_scores_by_market": regime,
            "range_scores_by_ticker": by_ticker, "range_latest": latest}.items():
        frame.to_csv(data / f"{name}.csv", index=False, encoding="utf-8-sig")
    (root / "range_metadata.json").write_text(json.dumps({"as_of": str(ranges.Date.max().date()), "model_version": MODEL_VERSION,
        "synthetic": cfg.demo, "tickers": list(cfg.tickers), "backtest_sessions": cfg.backtest_sessions,
        "calibration_sessions": cfg.calibration_sessions, "vol_halflife": cfg.vol_halflife, "long_halflife": cfg.long_halflife,
        "prob_version": "prob-v1", "price_start": cfg.start}, ensure_ascii=False, indent=2), encoding="utf-8")
    create_charts(ranges, prices, cfg, root / "charts")
    import direction_US
    direction = direction_US.run_direction(prices, cfg.tickers, data, live=not cfg.demo,
        recorded_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")) if not cfg.demo else None
    import picks_US
    picks = picks_US.run_picks(data, start=cfg.start, live=os.environ.get("PICKS_LIVE", "1") == "1", offline=cfg.offline,
        recorded_at=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")) if not cfg.demo else None
    write_report(latest_tab, overall, regime, live, ranges, cfg, root, prob, direction, picks)
    if not cfg.demo:
        import app_export  # one small JSON for the app in app/
        app_export.export(data)
    print(overall.round(2).to_string(index=False))
    LOG.info("Completed: %s", (root / "index.html").resolve())
    return ranges, overall, regime


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", default=RANGE_TICKERS)
    parser.add_argument("--start", default="2006-01-01")
    parser.add_argument("--backtest-sessions", type=int, default=756)
    parser.add_argument("--calibration-sessions", type=int, default=1008)
    parser.add_argument("--vol-halflife", type=int, default=20)
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--offline", action="store_true")
    parser.add_argument("--output")
    a = vars(parser.parse_args())
    a["tickers"] = tuple(dict.fromkeys(t.strip().upper() for t in a["tickers"].split(",") if t.strip()))
    a["output"] = a["output"] or ("output_demo" if a["demo"] else "output")
    if not a["tickers"] or min(a["backtest_sessions"], a["calibration_sessions"], a["vol_halflife"]) <= 0:
        parser.error("Specify tickers and positive settings")
    return RangeConfig(**a)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        run(parse_args())
    except Exception:
        LOG.exception("Range forecast failed. No report was produced.")
        raise SystemExit(1)
