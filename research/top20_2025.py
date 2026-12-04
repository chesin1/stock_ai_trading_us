"""Universe fixed with what was known on 2024-12-31: the 20 largest US companies by market cap.
Compare 2025-01 -> now: S&P 500, Nasdaq-100, simple rules and the AI's picks. No hindsight in the list."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import _setup
import numpy as np, pandas as pd
import daily_US as base, direction_US as dr, range_US

# approx market cap $bn on 2024-12-31 (US companies; GOOGL counts both share classes)
CAP = {"AAPL": 3785, "NVDA": 3289, "MSFT": 3134, "GOOGL": 2330, "AMZN": 2307, "META": 1478, "TSLA": 1296,
       "AVGO": 1087, "BRK-B": 978, "LLY": 732, "WMT": 726, "JPM": 675, "V": 615, "MA": 483, "XOM": 473,
       "ORCL": 466, "UNH": 466, "COST": 407, "PG": 394, "HD": 386}
T20 = list(CAP)
MINE = range_US.RANGE_TICKERS.split(",")
ALL = sorted(set(T20) | set(MINE))
COST = 0.001
out = _setup.out_dir("top20")
prices = base.load_prices(base.Config(tickers=tuple(ALL), start="2006-01-01", offline=_setup.OFFLINE, output=str(out)))
cal = prices["SPY"].index
adj = pd.DataFrame({t: prices[t].Close.reindex(cal) for t in ALL + ["SPY", "QQQ"]})

me = cal.to_series().groupby(cal.to_period("M")).max()
decide = [d for d in me if d >= pd.Timestamp("2024-12-31") and cal.get_loc(d) + 1 < len(cal)]
exec_ = [cal[cal.get_loc(d) + 1] for d in decide] + [cal[-1]]
print("first trade", exec_[0].date(), "last price", cal[-1].date(), "months", len(decide))

# AI: our 3-model ensemble, 1-month horizon, retrained every month on outcomes known at that date
usable, _, cols = dr.horizon_panel(prices, T20, 21)
ai_prob = {}
for d in decide:
    train = dr.known_training(usable, cal, d)
    test = usable.loc[usable.Date == d]
    ai_prob[d] = pd.Series(dr.predict_block(train, test, cols)["Ensemble"], index=test.Ticker.values)
usable12, _, cols12 = dr.horizon_panel(prices, T20, 252)
ai12 = {}
for d in decide:
    train = dr.known_training(usable12, cal, d)
    test = usable12.loc[usable12.Date == d]
    ai12[d] = pd.Series(dr.predict_block(train, test, cols12)["Ensemble"], index=test.Ticker.values)

s = adj[T20]
mom = s.shift(21) / s.shift(252) - 1
vol = s.pct_change(fill_method=None).rolling(63, min_periods=60).std()
trend = adj.SPY > adj.SPY.rolling(200).mean()


def pick(rule, d):
    if rule == "SPY": return pd.Series({"SPY": 1.0})
    if rule == "QQQ": return pd.Series({"QQQ": 1.0})
    if rule == "Top20EW": names = T20
    elif rule == "MineEW": names = MINE
    elif rule == "Mom5": names = list(mom.loc[d].nlargest(5).index)
    elif rule == "LowVol10": names = list(vol.loc[d].nsmallest(10).index)
    elif rule == "Top20Trend": names = T20 if trend.loc[d] else []
    elif rule == "AI1M_Top5": names = list(ai_prob[d].nlargest(5).index)
    elif rule == "AI12M_Top5": names = list(ai12[d].nlargest(5).index)
    elif rule == "AI1M_Bottom5": names = list(ai_prob[d].nsmallest(5).index)
    return pd.Series(1 / len(names), names) if names else pd.Series(dtype=float)


def run(rule):
    if rule == "Top20Cap":  # buy once at start with 2024-end cap weights, hold
        w = pd.Series(CAP, dtype=float); w /= w.sum()
        v = (adj.loc[exec_[0]:, T20] / adj.loc[exec_[0], T20] * w).sum(axis=1)
        return v / v.iloc[0]
    vals, prev, v = [(exec_[0], 1.0)], pd.Series(dtype=float), 1.0
    for i, d in enumerate(decide):
        a, b = exec_[i], exec_[i + 1]
        w = pick(rule, d)
        u = w.index.union(prev.index)
        v *= 1 - COST * w.reindex(u, fill_value=0).sub(prev.reindex(u, fill_value=0)).abs().sum() if rule not in ("SPY", "QQQ") or i == 0 else 1
        seg = (adj.loc[a:b, w.index] / adj.loc[a, w.index] * w).sum(axis=1) if len(w) else pd.Series(1.0, adj.loc[a:b].index)
        for day, x in seg.iloc[1:].items():
            vals.append((day, v * x))
        v *= seg.iloc[-1]
        prev = w
    return pd.Series(dict(vals))


KO = {"SPY": "S&P 500 (SPY)", "QQQ": "나스닥100 (QQQ)", "Top20Cap": "상위20 시총비중 그냥보유", "Top20EW": "상위20 똑같이",
      "Mom5": "상위20 중 모멘텀 5", "LowVol10": "상위20 중 저변동성 10", "Top20Trend": "상위20+추세필터",
      "AI1M_Top5": "AI 1달 예측 상위5", "AI12M_Top5": "AI 1년 예측 상위5", "AI1M_Bottom5": "(참고) AI 1달 예측 하위5",
      "MineEW": "(참고) 내 20종목 똑같이*"}
V = pd.DataFrame({k: run(k) for k in KO}).ffill()
rows = []
for k in KO:
    x = V[k]
    y25 = x.loc[:"2025"].iloc[-1] / x.iloc[0] - 1
    y26 = x.iloc[-1] / x.loc[:"2025"].iloc[-1] - 1
    m = x.resample("ME").last(); mq = V.QQQ.resample("ME").last()
    beat = int((m.pct_change().dropna() > mq.pct_change().dropna()).sum())
    rows.append([KO[k], 100 * (x.iloc[-1] - 1), 100 * y25, 100 * y26, 100 * (x / x.cummax() - 1).min(), beat])
r = pd.DataFrame(rows, columns=["방법", "전체수익%", "2025년%", "2026년(~12/3)%", "최대손실%", "나스닥 이긴 달"]).round(1)
pd.set_option("display.width", 250)
print(r.sort_values("전체수익%", ascending=False).to_string(index=False))
print("months:", len(V.QQQ.resample("ME").last().pct_change().dropna()))
print("\nAI 1달 상위5 선택 기록:")
for d in decide[:: 3]:
    print(d.date(), list(ai_prob[d].nlargest(5).index))
print("\n종목별 전체 수익% (2025-01-02~):")
print((100 * (adj.loc[exec_[0]:, T20].iloc[-1] / adj.loc[exec_[0], T20] - 1)).round(0).sort_values(ascending=False).to_dict())
r.to_csv(out / "top20_2025_result.csv", index=False, encoding="utf-8-sig")
V.to_csv(out / "top20_2025_values.csv")
