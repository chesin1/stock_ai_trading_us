"""Is the AI top-5 result from top20_2025.py luck? Random picks, and the same rule on 2012~ history.
Run top20_2025.py and direction_backtest.py first."""
import _setup
import numpy as np, pandas as pd
V = pd.read_csv(_setup.OUT / "top20" / "top20_2025_values.csv", index_col=0, parse_dates=True)
m = V.resample("ME").last().pct_change().dropna()
ex = m["AI1M_Top5"] - m["QQQ"]
print(f"AI상위5 - 나스닥 월평균 {100*ex.mean():.2f}%p, t값 {ex.mean()/ex.std()*np.sqrt(len(ex)):.2f}, 개월 {len(ex)}")

# 1) random 5 of the same 20, monthly, 2000 draws
CAP = ["AAPL","NVDA","MSFT","GOOGL","AMZN","META","TSLA","AVGO","BRK-B","LLY","WMT","JPM","V","MA","XOM","ORCL","UNH","COST","PG","HD"]
px = pd.concat({t: pd.read_csv(_setup.ROOT / "cache" / "price_only" / f"{t}.csv", index_col=0, parse_dates=True)["Close"] for t in CAP + ["SPY"]}, axis=1)
px = px.loc[px.SPY.notna()]
cal = px.index
me = cal.to_series().groupby(cal.to_period("M")).max()
dec = [d for d in me if d >= pd.Timestamp("2024-12-31") and cal.get_loc(d) + 1 < len(cal)]
ex_ = [cal[cal.get_loc(d) + 1] for d in dec] + [cal[-1]]
R = np.array([(px.loc[ex_[i + 1], CAP] / px.loc[ex_[i], CAP] - 1).to_numpy() for i in range(len(dec))])
rng = np.random.default_rng(0)
tot = []
for _ in range(5000):
    g = 1.0
    for i in range(len(dec)):
        g *= 1 + R[i, rng.choice(20, 5, replace=False)].mean() - 0.001
    tot.append(100 * (g - 1))
tot = np.array(tot)
ai = 100 * (V.AI1M_Top5.iloc[-1] - 1)
print(f"무작위 5개(같은 20종목) 중간값 {np.median(tot):.1f}%, 상위5% 경계 {np.percentile(tot,95):.1f}%, AI {ai:.1f}% → 무작위가 AI 이상인 비율 {100*(tot>=ai).mean():.1f}%")

# 2) same rule in 2012-2024 on the original 20-stock backtest (walk-forward probabilities already computed)
bt = pd.read_csv(_setup.OUT / "direction" / "data" / "direction_backtest.csv", usecols=["Date","Ticker","Horizon","Model","ProbUp","ActualReturn"], parse_dates=["Date"])
e = bt.loc[(bt.Horizon == "1M") & (bt.Model == "Ensemble")]
dates = e.Date.drop_duplicates()
mends = dates.groupby(dates.dt.to_period("M")).max()
e = e.loc[e.Date.isin(mends)]
rows = []
for d, g in e.groupby("Date"):
    rows.append({"Date": d, "Top5": g.nlargest(5, "ProbUp").ActualReturn.mean(), "Bottom5": g.nsmallest(5, "ProbUp").ActualReturn.mean(), "All": g.ActualReturn.mean()})
h = pd.DataFrame(rows).set_index("Date")
h["Year"] = h.index.year
y = h.groupby("Year")[["Top5", "All", "Bottom5"]].apply(lambda x: 100 * ((1 + x).prod() - 1)).round(1)
y["AI가 이김"] = y.Top5 > y.All
print("\n같은 규칙(AI 1달 상위5)을 과거 2012~에 적용 (원래 20종목, 모두 그 시점 정보만):")
print(y.to_string())
d = h.Top5 - h.All
print(f"전체 {len(h)}개월: 상위5 - 전체평균 월 {100*d.mean():.2f}%p, t값 {d.mean()/d.std()*np.sqrt(len(d)):.2f}, 이긴 해 {int(y['AI가 이김'].sum())}/{len(y)}")
