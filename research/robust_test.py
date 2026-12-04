"""Robustness: is momentum's edge real, or the hindsight-picked universe?"""
import _setup  # noqa: F401  (repo root on the import path)
import sys
from pathlib import Path
import numpy as np, pandas as pd

COST = 0.001


def load(cache, names):
    px = pd.DataFrame({t: pd.read_csv(Path(cache) / f"{t}.csv", index_col=0, parse_dates=True)["Adj Close"] for t in names})
    return px.loc[px.iloc[:, -1].notna()].sort_index()


def backtest(px, names, rule, start, n=5, seed=None):
    """Signal at month-end close, trade next day's close, hold to next execution. Returns per-period returns."""
    idx = px.index
    me = idx.to_series().groupby(idx.to_period("M")).max()
    decide = [d for d in me if d >= pd.Timestamp(start) - pd.offsets.MonthBegin(1) and idx.get_loc(d) + 1 < len(idx)]
    exec_ = [idx[idx.get_loc(d) + 1] for d in decide]
    s = px[names]
    mom = s.shift(21) / s.shift(252) - 1
    vol = s.pct_change(fill_method=None).rolling(63, min_periods=60).std()
    spy = px["SPY"]; trend = spy > spy.rolling(200).mean()
    rng = np.random.default_rng(seed)
    out, prev = [], pd.Series(dtype=float)
    for i in range(len(decide) - 1):
        d, a, b = decide[i], exec_[i], exec_[i + 1]
        ok = s.loc[d].notna() & s.shift(252).loc[d].notna()
        nm = ok[ok].index
        if rule == "EW": pick = list(nm)
        elif rule == "Mom": pick = list(mom.loc[d, nm].nlargest(n).index)
        elif rule == "LowVol": pick = list(vol.loc[d, nm].nsmallest(n).index)
        elif rule == "Random": pick = list(rng.choice(nm, n, replace=False))
        elif rule == "EWTrend": pick = list(nm) if trend.loc[d] else []
        elif rule == "MomTrend": pick = list(mom.loc[d, nm].nlargest(n).index) if trend.loc[d] else []
        elif rule == "SPY": pick = ["SPY"]
        elif rule == "SPYTrend": pick = ["SPY"] if trend.loc[d] else []
        w = pd.Series(1 / len(pick), pick) if pick else pd.Series(dtype=float)
        u = w.index.union(prev.index)
        cost = COST * w.reindex(u, fill_value=0).sub(prev.reindex(u, fill_value=0)).abs().sum()
        r = (px.loc[b, w.index] / px.loc[a, w.index] - 1).fillna(0) if len(w) else pd.Series(dtype=float)
        out.append((b, float((w * r).sum()) - cost))
        prev = w
    return pd.Series(dict(out))


def etf_cache(names):
    """Sector ETFs are not part of the site's price cache; download them once."""
    folder = _setup.ROOT / "cache" / "etf"
    if not all((folder / f"{t}.csv").exists() for t in names):
        import yfinance as yf
        folder.mkdir(parents=True, exist_ok=True)
        d = yf.download(names, start="2006-01-01", auto_adjust=False, progress=False, group_by="ticker")
        for t in names:
            d[t].dropna(subset=["Close"]).to_csv(folder / f"{t}.csv")
    return folder


def stats(r):
    eq = (1 + r).cumprod(); yrs = (r.index[-1] - r.index[0]).days / 365.25
    return 100 * (eq.iloc[-1] ** (1 / yrs) - 1), 100 * (eq / eq.cummax() - 1).min()


STOCKS = "AAPL,MSFT,AMZN,NVDA,GOOGL,META,BRK-B,TSLA,JPM,AVGO,ADBE,NFLX,CRM,AMD,SMCI,NOW,ASML,MSCI,CDNS,COST".split(",")
px = load(sys.argv[1] if len(sys.argv) > 1 else _setup.ROOT / "cache" / "price_only", STOCKS + ["SPY"])

print("== 시험1: 20종목에서 모멘텀 5개 vs 아무거나 5개 (200번) ==")
mom = stats(backtest(px, STOCKS, "Mom", "2012-01-01"))[0]
rand = np.array([stats(backtest(px, STOCKS, "Random", "2012-01-01", seed=k))[0] for k in range(200)])
print(f"모멘텀 연 {mom:.1f}%, 무작위 5개 중간값 {np.median(rand):.1f}% (범위 {rand.min():.1f}~{rand.max():.1f}%), 무작위가 모멘텀보다 높은 비율 {100*(rand>=mom).mean():.0f}%")

print("\n== 시험2: 크게 오른 4종목(NVDA, SMCI, AMD, TSLA) 빼고 ==")
rest = [t for t in STOCKS if t not in ("NVDA", "SMCI", "AMD", "TSLA")]
for rule in ["SPY", "EW", "Mom"]:
    c, m = stats(backtest(px, rest, rule, "2012-01-01")); print(f"{rule:5s} 연 {c:.1f}%  최대손실 {m:.1f}%")

print("\n== 시험3: 업종 ETF 9개 (생존자 편향 없음), 2007~ (2008 금융위기 포함) ==")
SEC = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB"]
ex = load(sys.argv[2] if len(sys.argv) > 2 else etf_cache(SEC + ["SPY"]), SEC + ["SPY"])
res = {}
for rule, n in [("SPY", 1), ("EW", 9), ("Mom", 3), ("LowVol", 3), ("SPYTrend", 1), ("EWTrend", 9), ("MomTrend", 3)]:
    r = backtest(ex, SEC, rule, "2007-01-01", n=n); res[rule] = r
    c, m = stats(r); c2, _ = stats(r.loc["2015":])
    y = (1 + r).groupby(r.index.year).prod() - 1
    print(f"{rule:9s} 연 {c:5.1f}%  최대손실 {m:6.1f}%  2008년 {100*y.get(2008, np.nan):6.1f}%  2022년 {100*y.get(2022, np.nan):6.1f}%  2015~ 연 {c2:5.1f}%")
Y = pd.DataFrame({k: (1 + v).groupby(v.index.year).prod() - 1 for k, v in res.items()})
print("SPY보다 높았던 해 (총", len(Y), "년):", {k: int((Y[k] > Y.SPY).sum()) for k in Y if k != "SPY"})
