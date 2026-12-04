"""Monthly-rebalanced strategies on the 20 stocks vs S&P 500, with only past data at each decision.

Signal from the close of the last trading day of month m; trade at the NEXT day's close
(one-day delay), hold until the next rebalance. Cost 0.1% per unit of turnover.
Cash earns 0% (conservative). Prices are dividend-adjusted (total return)."""
import _setup  # noqa: F401  (repo root on the import path)
import sys
from pathlib import Path
import numpy as np, pandas as pd

CACHE = Path(sys.argv[1]) if len(sys.argv) > 1 else _setup.ROOT / "cache" / "price_only"
T = "AAPL,MSFT,AMZN,NVDA,GOOGL,META,BRK-B,TSLA,JPM,AVGO,ADBE,NFLX,CRM,AMD,SMCI,NOW,ASML,MSCI,CDNS,COST".split(",")
COST = 0.001
px = pd.DataFrame({t: pd.read_csv(CACHE / f"{t}.csv", index_col=0, parse_dates=True)["Adj Close"] for t in T + ["SPY"]})
px = px.loc[px.SPY.notna()].sort_index()
ret = px.pct_change(fill_method=None)
spy = px.SPY
stocks = px[T]

# signals known at each close
mom = stocks.shift(21) / stocks.shift(252) - 1          # 12-1 month momentum
vol = ret[T].rolling(63, min_periods=60).std()
trend_on = spy > spy.rolling(200).mean()
has_hist = stocks.notna() & stocks.shift(252).notna()      # traded at least a year

month_end = px.index.to_series().groupby(px.index.to_period("M")).max()
decide = month_end[month_end >= "2011-12-01"].values[:-0 or None]
start = pd.Timestamp("2012-01-01")


def weights_for(day, rule):
    ok = has_hist.loc[day]
    names = ok[ok].index
    if rule == "EqualWeight":
        w = pd.Series(1.0, names)
    elif rule == "Momentum":
        w = pd.Series(1.0, mom.loc[day, names].nlargest(5).index)
    elif rule == "LowVol":
        w = pd.Series(1.0, vol.loc[day, names].nsmallest(10).index)
    elif rule == "Trend":
        w = pd.Series(1.0, names) if trend_on.loc[day] else pd.Series(dtype=float)
    elif rule == "MomentumTrend":
        w = pd.Series(1.0, mom.loc[day, names].nlargest(5).index) if trend_on.loc[day] else pd.Series(dtype=float)
    elif rule == "SPYTrend":
        return pd.Series({"SPY": 1.0}) if trend_on.loc[day] else pd.Series(dtype=float)
    return w / w.sum() if len(w) else w


def run(rule):
    idx = px.index
    daily = pd.Series(0.0, idx)
    prev = pd.Series(dtype=float)
    for i, d in enumerate(decide):
        if i + 1 >= len(decide) and d == idx[-1]:
            break
        w = weights_for(d, rule)
        k = idx.get_loc(d) + 1                                # trade next day's close
        end = idx.get_loc(decide[i + 1]) + 1 if i + 1 < len(decide) else len(idx) - 1
        if k >= len(idx):
            break
        turnover = w.reindex(w.index.union(prev.index), fill_value=0).sub(prev.reindex(w.index.union(prev.index), fill_value=0)).abs().sum()
        daily.iloc[k] -= COST * turnover
        seg = ret.iloc[k + 1:end + 1]
        if len(w):
            # buy-and-hold inside the month (weights drift)
            growth = (1 + seg[w.index].fillna(0)).cumprod()
            value = (growth * w).sum(axis=1)
            daily.iloc[k + 1:end + 1] += value.pct_change().fillna(value.iloc[0] - 1).to_numpy()
            drift = growth.iloc[-1] * w
            prev = drift / drift.sum()
        else:
            prev = w
    return daily.loc[daily.index >= start]


def stats(r):
    eq = (1 + r).cumprod()
    yrs = len(r) / 252
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    mdd = (eq / eq.cummax() - 1).min()
    sharpe = r.mean() / r.std() * np.sqrt(252)
    return cagr, r.std() * np.sqrt(252), sharpe, mdd


rules = ["SPYBuyHold", "EqualWeight", "Momentum", "LowVol", "Trend", "MomentumTrend", "SPYTrend"]
series = {"SPYBuyHold": ret.SPY.loc[ret.index >= start].fillna(0)}
for r in rules[1:]:
    series[r] = run(r)
S = pd.DataFrame(series)
KO = {"SPYBuyHold": "S&P500 그냥 보유", "EqualWeight": "20종목 똑같이", "Momentum": "모멘텀 상위5",
      "LowVol": "저변동성 10", "Trend": "20종목+추세필터", "MomentumTrend": "모멘텀+추세필터", "SPYTrend": "S&P500+추세필터"}
pd.set_option("display.width", 250)
for name, part in [("전체 2012~", S), ("2012~2019", S.loc[:"2019"]), ("2020~", S.loc["2020":])]:
    rows = []
    for c in S:
        cagr, v, sh, mdd = stats(part[c])
        rows.append([KO[c], 100 * cagr, 100 * v, sh, 100 * mdd])
    print(f"\n== {name} ==")
    print(pd.DataFrame(rows, columns=["전략", "연수익%", "변동성%", "샤프", "최대손실%"]).round(2).to_string(index=False))
yearly = (1 + S).groupby(S.index.year).prod() - 1
print("\n== 연도별 수익률 % ==")
print((100 * yearly).rename(columns=KO).round(1).to_string())
beat = (yearly.drop(columns="SPYBuyHold").gt(yearly.SPYBuyHold, axis=0)).sum()
print("\nS&P500보다 높았던 해 (총", len(yearly), "년):", beat.rename(KO).to_dict())
S.to_csv((Path(sys.argv[2]) if len(sys.argv) > 2 else _setup.out_dir("strategy")) / "strategy_daily.csv")
