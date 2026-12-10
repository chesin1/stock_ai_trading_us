"""Collect the daily results into one small file for the app: data/app.json.

Reads only the files the pipeline already wrote in data/, so it can also run on its own:
    python app_export.py
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
from pathlib import Path

import pandas as pd

NAMES = {
    "AAPL": "애플", "MSFT": "마이크로소프트", "AMZN": "아마존", "NVDA": "엔비디아", "GOOGL": "알파벳(구글)",
    "META": "메타", "BRK-B": "버크셔 해서웨이", "TSLA": "테슬라", "JPM": "JP모건", "AVGO": "브로드컴",
    "ADBE": "어도비", "NFLX": "넷플릭스", "CRM": "세일즈포스", "AMD": "AMD", "SMCI": "슈퍼마이크로",
    "NOW": "서비스나우", "ASML": "ASML", "MSCI": "MSCI", "CDNS": "케이던스", "COST": "코스트코",
    "LLY": "일라이 릴리", "WMT": "월마트", "V": "비자", "MA": "마스터카드", "XOM": "엑슨모빌",
    "ORCL": "오라클", "UNH": "유나이티드헬스", "PG": "P&G", "HD": "홈디포",
}
HORIZONS = ["1M", "3M", "6M", "9M", "12M"]
# signal -> (plain Korean name, how to show its value)
REASON_KO = {
    "ret1": ("어제 하루 주가 변화", "ret"), "ret5": ("최근 1주 주가 변화", "ret"),
    "ret21": ("최근 1달 주가 변화", "ret"), "ret63": ("최근 3달 주가 변화", "ret"),
    "gap": ("아침 시작가 (전날 대비)", "ret"), "range": ("하루 가격 폭", "plain"),
    "ma5": ("1주 평균 가격 대비", "ret"), "ma21": ("1달 평균 가격 대비", "ret"), "ma63": ("3달 평균 가격 대비", "ret"),
    "vol21": ("최근 1달 출렁임", "vol"), "vol63": ("최근 3달 출렁임", "vol"),
    "rsi": ("과열·침체 지수 (RSI)", "rsi"), "macd": ("추세 신호 (MACD)", "ret"),
    "volume_ratio": ("거래량", "volume"), "stock": ("이 종목의 과거 성향", None),
}
REPO = "https://github.com/chesin1/stock_ai_trading_us"


def _clean(x):
    """JSON-safe values: NaN -> None, numpy -> Python, round floats."""
    if isinstance(x, dict):
        return {k: _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float):
        return None if not math.isfinite(x) else round(x, 5)
    return x


def _read(data, name, **kw):
    path = data / name
    return pd.read_csv(path, **kw) if path.exists() else pd.DataFrame()


def _months(frame):
    if not len(frame):
        return []
    cols = ["HoldMonth", "Entry", "Exit", "Open", "Top5", "Bottom5", "All20", "QQQ", "SPY", "IC", "Picks"]
    out = frame[cols].copy()
    out["Open"] = out.Open.astype(str).str.lower() == "true"
    return out.to_dict("records")


def _show(v, kind):
    if v is None or not math.isfinite(v):
        return None
    if kind == "ret":
        return f"{v * 100:+.1f}%"
    if kind == "vol":
        return f"연 {v * math.sqrt(252) * 100:.0f}%"
    if kind == "rsi":
        return f"{(v + 0.5) * 100:.0f}점"
    if kind == "volume":
        return f"평소의 {math.exp(v):.1f}배"
    return f"{v * 100:.1f}%"


def _reasons(frame):
    """{ticker: {"market": delta, "top": [...]}} from a reasons CSV (direction_US.explain)."""
    out = {}
    for t, g in frame.groupby("Ticker"):
        m = g.loc[g.Feature == "market", "Delta"]
        top = []
        for r in g.loc[g.Rank > 0].sort_values("Rank").itertuples():
            label, kind = REASON_KO.get(r.Feature, (r.Feature, "plain"))
            value, typical = (float(r.Value), float(r.Typical)) if kind else (None, None)
            top.append({"key": r.Feature, "label": label, "value": _show(value, kind), "typical": _show(typical, kind),
                        "side": None if not kind else ("높음" if value > typical else "낮음"), "delta": float(r.Delta)})
        out[t] = {"market": float(m.iloc[0]) if len(m) else None, "prob": float(g.ProbUp.iloc[0]), "top": top}
    return out


def picks_part(data):
    import picks_US as pk
    log = _read(data, "picks_live_log.csv")
    summary = json.loads((data / "picks_summary.json").read_text(encoding="utf-8")) if (data / "picks_summary.json").exists() else {}
    live_sum, sim_sum = summary.get("live", {"Months": 0}), summary.get("simulated", {"Months": 0})
    current = None
    if len(log):
        last = log.loc[log.HoldMonth == log.HoldMonth.max()].sort_values("Rank")
        current = {"holdMonth": last.HoldMonth.iloc[0], "decisionDate": last.DecisionDate.iloc[0],
                   "recordedAt": last.RecordedAtUTC.iloc[0], "version": last.Version.iloc[0],
                   "ranking": [{"ticker": r.Ticker, "name": NAMES.get(r.Ticker, r.Ticker), "prob": r.ProbUp,
                                "rank": int(r.Rank), "group": r.Group} for r in last.itertuples()]}
        why = _read(data, "picks_reasons.csv")
        if len(why) and str(why.HoldMonth.iloc[0]) == str(current["holdMonth"]):
            current["reasons"] = _reasons(why)
    return {"universe": pk.PICK_UNIVERSE, "universeDate": pk.UNIVERSE_DATE, "version": pk.PICKS_VERSION,
            "current": current, "live": {"summary": live_sum, "verdict": pk.verdict(live_sum),
                                         "months": _months(_read(data, "picks_live_months.csv"))},
            "simulated": {"summary": sim_sum, "verdict": pk.verdict(sim_sum), "randomBeatPct": summary.get("simulated_random_beat_pct"),
                          "months": _months(_read(data, "picks_sim_months.csv"))}}


def stocks_part(data):
    d = _read(data, "direction_latest.csv")
    r = _read(data, "range_latest.csv")
    p = _read(data, "prob_latest.csv")
    why = _read(data, "direction_reasons.csv")
    why_by_h = {h: _reasons(g) for h, g in why.groupby("Horizon")} if len(why) else {}
    tickers = list(dict.fromkeys(d.Ticker)) if len(d) else []
    stocks = []
    for t in tickers:
        dt = d.loc[d.Ticker == t]
        up = {h: {m: float(g.ProbUp.iloc[0]) for m, g in dt.loc[dt.Horizon == h].groupby("Model")} for h in HORIZONS}
        rt = r.loc[(r.Ticker == t) & (r.Method == "Guarded")] if len(r) else r
        ranges = {}
        for h, g in rt.groupby("Horizon") if len(rt) else []:
            ranges[h] = {f"{int(row.Level * 100)}": {"low": row.Low, "high": row.High} for row in g.itertuples()}
            ranges[h]["calm"] = g.Market.iloc[0]
        pt = p.loc[p.Ticker == t] if len(p) else p
        events = {row.Horizon: {e: getattr(row, e) for e in ["Up", "Gain10", "Gain20", "Loss10", "Loss20"]} for row in pt.itertuples()}
        stocks.append({"ticker": t, "name": NAMES.get(t, t), "close": float(dt.Close.iloc[0]), "date": dt.Date.iloc[0],
                       "up": up, "ranges": ranges, "events": events,
                       "reasons": {h: why_by_h[h][t] for h in HORIZONS if t in why_by_h.get(h, {})}})
    return stocks


def checks_part(data):
    card = _read(data, "direction_scorecard.csv")
    cal = _read(data, "direction_calibration.csv")
    years = _read(data, "direction_by_year.csv")
    pc = _read(data, "prob_check.csv")
    rs = _read(data, "range_scores.csv")
    cov = rs.loc[(rs.Method == "Guarded")] if len(rs) else rs
    return {
        "direction": card[["Horizon", "Model", "N", "AccuracyPct", "AlwaysUpPct", "Period"]].to_dict("records") if len(card) else [],
        "calibration": cal.to_dict("records") if len(cal) else [],
        "byYear": years.to_dict("records") if len(years) else [],
        "events": pc.to_dict("records") if len(pc) else [],
        "rangeCoverage": cov[["Horizon", "Level", "Samples", "CoveragePct"]].to_dict("records") if len(cov) else [],
    }


def export(data_dir="data"):
    data = Path(data_dir)
    stocks = stocks_part(data)
    app = {"generatedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "asOf": stocks[0]["date"] if stocks else None, "repo": REPO,
           "picks": picks_part(data), "stocks": stocks, "checks": checks_part(data)}
    path = data / "app.json"
    path.write_text(json.dumps(_clean(app), ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return path


if __name__ == "__main__":
    print(export())
