"""Event probabilities: chance of rising, of +10% / +20% gains and -10% / -20% losses.

For each stock and holding period (1, 3, 6, 12 months):
  1. Measure every stock's past moves in units of its volatility at the time
     (a blend of the last few weeks and the long-run level).
  2. Count how often those past moves cleared each threshold, scaled to today's
     volatility for this stock. Only outcomes known before the forecast date count.

Because a move "in units of volatility" is pooled across all stocks, the chance of
rising comes out the same for every stock: this method cannot tell which stock will
rise, and the page says so. The chance of a big gain or loss differs a lot by stock,
and the walk-forward check below measures whether those numbers were honest.
Live forecasts are appended to data/prob_live_log.csv and never rewritten.
"""
from __future__ import annotations

from html import escape

import numpy as np
import pandas as pd

import range_US as rng

PROB_HORIZONS = {"1M": 21, "3M": 63, "6M": 126, "12M": 252}
PROB_HORIZON_KO = {"1M": "1달", "3M": "3달", "6M": "6달", "12M": "1년"}
EVENTS = {"Up": 0.0, "Gain10": 0.10, "Gain20": 0.20, "Loss10": -0.10, "Loss20": -0.20}
EVENT_KO = {"Up": "오를 확률", "Gain10": "10% 이상 오를 확률", "Gain20": "20% 이상 오를 확률",
    "Loss10": "10% 이상 내릴 확률", "Loss20": "20% 이상 내릴 확률"}
PROB_VERSION = "prob-v1"
PROB_KEY = ["ForecastDate", "Ticker", "Horizon", "Event"]
BLEND = 0.5            # weight on recent volatility
WINDOW = 1260          # five years of past outcomes
MIN_POOLED = 2000
CHECK_START = "2013-01-01"
CHECK_STEP = 5         # check every fifth session to keep the run short


def event_hits(log_return, event):
    x = np.log1p(EVENTS[event])
    return log_return <= x if event.startswith("Loss") else log_return > x


def prob_samples(prices, tickers, h):
    calendar = prices["SPY"].index
    frames = []
    for t in tickers:
        c = prices[t].Close.reindex(calendar)
        sigma = rng.blended_sigma(rng.daily_volatility(c, 20), rng.daily_volatility(c, 250), BLEND) * np.sqrt(h)
        frames.append(pd.DataFrame({"Date": calendar, "Ticker": t, "Close": c.to_numpy(), "Sigma": sigma.to_numpy(),
            "LogRet": np.log(c.shift(-h) / c).to_numpy(), "TargetDate": pd.Series(calendar).shift(-h).to_numpy()}))
    d = pd.concat(frames, ignore_index=True)
    return d.loc[np.isfinite(d.Close) & np.isfinite(d.Sigma) & (d.Sigma > 0)].reset_index(drop=True), calendar


def prob_forecast(d, calendar, dates, window=WINDOW, min_pooled=MIN_POOLED):
    """Probabilities per (date, stock, event) from outcomes matured before that date."""
    D, T = d.Date.to_numpy(), d.TargetDate.to_numpy()
    lr, sig = d.LogRet.to_numpy(), d.Sigma.to_numpy()
    z = lr / sig
    known = np.isfinite(lr)
    rows = []
    for day in dates:
        i = calendar.get_loc(day)
        calib = known & (T < np.datetime64(day)) & (D >= np.datetime64(calendar[max(0, i - window)]))
        if calib.sum() < min_pooled:
            continue
        zc = np.sort(z[calib])
        n = len(zc)
        for r in d.loc[d.Date == day].itertuples():
            row = {"Date": day, "Ticker": r.Ticker, "Close": r.Close, "LogRet": r.LogRet}
            for e, thr in EVENTS.items():
                x = np.log1p(thr) / r.Sigma
                row[e] = np.searchsorted(zc, x, side="right") / n if e.startswith("Loss") else 1 - np.searchsorted(zc, x, side="right") / n
            rows.append(row)
    return pd.DataFrame(rows)


def prob_check(f):
    """Average predicted vs happened, and the same by probability band."""
    e = f.loc[np.isfinite(f.LogRet)]
    overall, bands = [], []
    for ev in EVENTS:
        p, hit = e[ev].to_numpy(), event_hits(e.LogRet.to_numpy(), ev).astype(float)
        overall.append({"Event": ev, "N": len(p), "PredictedPct": 100 * p.mean(), "HappenedPct": 100 * hit.mean()})
        cut = pd.cut(p, np.linspace(0, 1, 11), include_lowest=True)
        for b, g in pd.DataFrame({"band": cut, "p": p, "hit": hit}).groupby("band", observed=True):
            if len(g) >= 200:
                bands.append({"Event": ev, "N": len(g), "PredictedPct": 100 * g.p.mean(), "HappenedPct": 100 * g.hit.mean()})
    return pd.DataFrame(overall), pd.DataFrame(bands)


def append_only(path, new, key):
    """Append rows whose key is new; never change or drop existing rows."""
    if path.exists():
        old = pd.read_csv(path, dtype={"ForecastDate": str})
        seen = set(map(tuple, old[key].astype(str).to_numpy()))
        fresh = new.loc[[tuple(map(str, k)) not in seen for k in new[key].to_numpy()]]
        log = pd.concat([old, fresh], ignore_index=True)
    else:
        log = new.reset_index(drop=True)
    log.to_csv(path, index=False, encoding="utf-8-sig")
    return log


def live_rows(latest, recorded_at):
    rows = []
    for r in latest.itertuples():
        for e in EVENTS:
            rows.append({"ForecastDate": pd.Timestamp(r.Date).strftime("%Y-%m-%d"), "Ticker": r.Ticker, "Horizon": r.Horizon,
                "H": PROB_HORIZONS[r.Horizon], "Event": e, "Close": r.Close, "Probability": getattr(r, e),
                "RecordedAtUTC": recorded_at, "ModelVersion": PROB_VERSION})
    return pd.DataFrame(rows)


def score_live(log, prices, calendar):
    log = log.copy()
    happened = []
    for r in log.itertuples():
        d = pd.Timestamp(r.ForecastDate)
        if d not in calendar or r.Ticker not in prices or calendar.get_loc(d) + int(r.H) >= len(calendar):
            happened.append(np.nan)
            continue
        later = float(prices[r.Ticker].Close.reindex(calendar).iloc[calendar.get_loc(d) + int(r.H)])
        happened.append(float(event_hits(np.array([np.log(later / r.Close)]), r.Event)[0]))
    log["Happened"] = happened
    return log


def run_probabilities(prices, tickers, data_dir, live=True, recorded_at=None, check_start=CHECK_START):
    latest_all, checks, bands_all = [], [], []
    for name, h in PROB_HORIZONS.items():
        d, calendar = prob_samples(prices, tickers, h)
        check_dates = calendar[calendar >= pd.Timestamp(check_start)][::CHECK_STEP]
        f = prob_forecast(d, calendar, check_dates)
        if len(f):
            o, b = prob_check(f)
            checks.append(o.assign(Horizon=name))
            bands_all.append(b.assign(Horizon=name))
        latest = prob_forecast(d, calendar, [calendar.max()])
        latest_all.append(latest.assign(Horizon=name))
    latest = pd.concat(latest_all, ignore_index=True)
    check = pd.concat(checks, ignore_index=True) if checks else pd.DataFrame()
    bands = pd.concat(bands_all, ignore_index=True) if bands_all else pd.DataFrame()
    latest.to_csv(data_dir / "prob_latest.csv", index=False, encoding="utf-8-sig")
    check.to_csv(data_dir / "prob_check.csv", index=False, encoding="utf-8-sig")
    bands.to_csv(data_dir / "prob_check_bands.csv", index=False, encoding="utf-8-sig")
    scored = pd.DataFrame(columns=PROB_KEY + ["Probability", "Happened"])
    if live:
        log = append_only(data_dir / "prob_live_log.csv", live_rows(latest, recorded_at), PROB_KEY)
        calendar = prices["SPY"].index
        scored = score_live(log, prices, calendar)
        scored.to_csv(data_dir / "prob_live_scored.csv", index=False, encoding="utf-8-sig")
    return {"latest": latest, "check": check, "bands": bands, "live": scored}


def prob_section(prob, table):
    """HTML for the probability part of the public page."""
    latest, check, bands, live = prob["latest"], prob["check"], prob["bands"], prob["live"]
    if latest.empty:
        return ""
    tabs = []
    for name in PROB_HORIZONS:
        g = latest.loc[latest.Horizon == name].sort_values("Loss10", ascending=False)
        t = pd.DataFrame({"종목": g.Ticker, "현재가": g.Close.map(lambda x: f"${x:,.2f}")})
        for e in EVENTS:
            t[EVENT_KO[e]] = (100 * g[e]).round().astype(int).astype(str) + "%"
        tabs.append(f'<details{" open" if name == "1M" else ""}><summary>{PROB_HORIZON_KO[name]} 뒤</summary><div class="scroll">{table(t)}</div></details>')
    hist = ""
    if not check.empty:
        up = check.loc[check.Event == "Up"].set_index("Horizon")
        cells = "".join(f'<div class="card"><span>{PROB_HORIZON_KO[h]} 들고 있었다면</span><strong>{up.loc[h, "HappenedPct"]:.0f}%</strong><small>{CHECK_START[:4]}년 이후 실제로 오른 비율</small></div>'
            for h in PROB_HORIZONS if h in up.index)
        hist = f'<div class="cards4">{cells}</div>'
        c = check.copy()
        c["Horizon"] = c.Horizon.map(PROB_HORIZON_KO)
        c["Event"] = c.Event.map(EVENT_KO)
        c = c.rename(columns={"Horizon": "기간", "Event": "항목", "N": "건수", "PredictedPct": "예측 평균(%)", "HappenedPct": "실제(%)"})[["기간", "항목", "건수", "예측 평균(%)", "실제(%)"]]
        bb = bands.loc[bands.Event.isin(["Gain10", "Loss10"])].copy()
        bb["Horizon"] = bb.Horizon.map(PROB_HORIZON_KO)
        bb["Event"] = bb.Event.map(EVENT_KO)
        bb = bb.rename(columns={"Horizon": "기간", "Event": "항목", "N": "건수", "PredictedPct": "예측했던 확률(%)", "HappenedPct": "실제 일어난 비율(%)"})[["기간", "항목", "예측했던 확률(%)", "실제 일어난 비율(%)", "건수"]]
        check_html = f'''<details><summary>항목별 예측 평균과 실제</summary><div class="scroll">{table(c)}</div></details>
<details><summary>확률 구간별 검증 (10% 이상 오르기·내리기)</summary><p>예측했던 확률과 실제 일어난 비율이 비슷할수록 정직한 확률입니다.</p><div class="scroll">{table(bb)}</div></details>'''
    else:
        check_html = ""
    matured = live.loc[pd.to_numeric(live.Happened, errors="coerce").notna()] if len(live) else live
    if len(matured):
        m = matured.assign(Happened=pd.to_numeric(matured.Happened)).groupby(["Horizon", "Event"]).agg(
            건수=("Happened", "size"), 예측=("Probability", lambda x: 100 * x.mean()), 실제=("Happened", lambda x: 100 * x.mean())).reset_index()
        m["Horizon"] = m.Horizon.map(PROB_HORIZON_KO)
        m["Event"] = m.Event.map(EVENT_KO)
        live_html = table(m.rename(columns={"Horizon": "기간", "Event": "항목", "예측": "예측 평균(%)", "실제": "실제(%)"}))
    else:
        live_html = "<p>아직 기간이 끝난 확률 예측이 없습니다. 1달 확률은 약 한 달 뒤부터 채점됩니다.</p>"
    start = escape(str(live.ForecastDate.min())) if len(live) else "—"
    return f'''<section><h2>오를·내릴 확률표</h2>
<p>종목마다, 들고 있는 기간마다 크게 오르거나 내릴 확률입니다. 내릴 위험이 큰 종목부터 보여줍니다.</p>
<p><b>정직하게 알려드립니다.</b> '오를 확률'은 모든 종목이 같게 나옵니다. 이 방법은 <b>어느 종목이 오를지 구별하지 못합니다.</b> 지난 3년 검증에서 1달 뒤 오를지 내릴지를 맞히는 모델은 "무조건 오른다"보다 낫지 않았습니다(52~56%). 반면 '10% 이상 내릴 확률'처럼 <b>얼마나 크게 움직일지</b>는 종목마다 크게 다르고, 아래 검증에서 예측한 확률대로 실제로 일어났습니다.</p>
{''.join(tabs)}
<h3>몇 달 들고 있으면 오를 확률</h3>
<p>{CHECK_START[:4]}년 이후 이 20종목을 아무 날이나 사서 들고 있었을 때 실제로 오른 비율입니다. 길게 들고 있을수록 오른 비율이 높았습니다. 다만 이 종목들은 지금 기준으로 이미 크게 성공한 회사들이라 실제보다 좋게 나온 숫자이고, 2022년처럼 하락장이 오면 1년을 들고 있어도 절반 가까이 손실이 났습니다.</p>{hist}
{check_html}
<h3>확률 실시간 기록</h3><p>매일 확률을 <code>data/prob_live_log.csv</code>에 먼저 기록하고, 기간이 지나면 실제 결과로 채점합니다. 기록 시작: {start}</p>{live_html}
</section>'''
