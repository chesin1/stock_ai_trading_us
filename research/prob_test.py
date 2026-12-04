"""Event probabilities: chance of rising, of +10%/+20% gains and -10%/-20% losses.

For each stock and horizon (1, 3, 6, 12 months) the probability comes from past outcomes
known at the time:
  Own       - the stock's own past moves over the same horizon (last 5 years)
  VolScaled - all stocks' past moves in units of volatility, times today's volatility
  Blend     - the average of the two
Walk-forward check: when a method said 15%, did it happen about 15% of the time?
"""
import _setup  # noqa: F401  (repo root on the import path)
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import daily_US as base
import range_US

TICKERS = tuple(range_US.RANGE_TICKERS.split(","))
HORIZONS = {"1M": 21, "3M": 63, "6M": 126, "12M": 252}
EVENTS = {"Up": 0.0, "Gain10": 0.10, "Gain20": 0.20, "Loss10": -0.10, "Loss20": -0.20}
WINDOW = 1260
STEP = 5


def event_hits(log_ret, name):
    x = np.log1p(EVENTS[name])
    return log_ret <= x if name.startswith("Loss") else log_ret > x


def build(prices, h):
    calendar = prices["SPY"].index
    frames = []
    for t in TICKERS:
        c = prices[t].Close.reindex(calendar)
        s = range_US.blended_sigma(range_US.daily_volatility(c, 20), range_US.daily_volatility(c, 250), 0.5) * np.sqrt(h)
        frames.append(pd.DataFrame({"Date": calendar, "Ticker": t, "Close": c.to_numpy(), "Sigma": s.to_numpy(),
            "LogRet": np.log(c.shift(-h) / c).to_numpy(), "TargetDate": pd.Series(calendar).shift(-h).to_numpy()}))
    d = pd.concat(frames, ignore_index=True)
    return d.loc[np.isfinite(d.Close) & np.isfinite(d.Sigma) & (d.Sigma > 0)].reset_index(drop=True), calendar


def forecast(d, calendar, h, dates):
    D, T, tick = d.Date.to_numpy(), d.TargetDate.to_numpy(), d.Ticker.to_numpy()
    lr, sig = d.LogRet.to_numpy(), d.Sigma.to_numpy()
    z = lr / sig
    known = np.isfinite(lr)
    rows = []
    for day in dates:
        i = calendar.get_loc(day)
        calib = known & (T < np.datetime64(day)) & (D >= np.datetime64(calendar[max(0, i - WINDOW)]))
        if calib.sum() < 2000:
            continue
        zc = z[calib]
        today = d.loc[d.Date == day]
        for r in today.itertuples():
            own = calib & (tick == r.Ticker)
            if own.sum() < 250:
                continue
            row = {"Date": day, "Ticker": r.Ticker, "Horizon": h, "Close": r.Close, "LogRet": r.LogRet}
            for e in EVENTS:
                p_own = event_hits(lr[own], e).mean()
                x = np.log1p(EVENTS[e]) / r.Sigma
                p_vol = (zc <= x).mean() if e.startswith("Loss") else (zc > x).mean()
                row[f"{e}_Own"], row[f"{e}_VolScaled"], row[f"{e}_Blend"] = p_own, p_vol, (p_own + p_vol) / 2
            rows.append(row)
    return pd.DataFrame(rows)


def calibration(f):
    e = f.loc[np.isfinite(f.LogRet)]
    out, bins = [], []
    for ev in EVENTS:
        hit = event_hits(e.LogRet.to_numpy(), ev).astype(float)
        clim = e.groupby("Date")[f"{ev}_Own"].transform("mean")  # pooled past base rate
        for m in ["Own", "VolScaled", "Blend"]:
            p = e[f"{ev}_{m}"].to_numpy()
            out.append({"Event": ev, "Method": m, "Predicted": 100 * p.mean(), "Happened": 100 * hit.mean(),
                "Brier": np.mean((p - hit) ** 2), "BrierClimatology": np.mean((clim - hit) ** 2)})
            if m == "Blend":
                cut = pd.cut(p, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1], include_lowest=True)
                g = pd.DataFrame({"bin": cut, "p": p, "hit": hit}).groupby("bin", observed=True)
                for b, x in g:
                    bins.append({"Event": ev, "Bin": str(b), "N": len(x), "Predicted": 100 * x.p.mean(), "Happened": 100 * x.hit.mean()})
    s = pd.DataFrame(out)
    s["SkillVsBaseRatePct"] = 100 * (1 - s.Brier / s.BrierClimatology)
    return s, pd.DataFrame(bins)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else _setup.out_dir("prob")
    (out / "data").mkdir(parents=True, exist_ok=True)
    prices = base.load_prices(base.Config(tickers=TICKERS, start="2006-01-01", offline=_setup.OFFLINE, output=str(out)))
    common = min(f.dropna(subset=["Close"]).index.max() for f in prices.values())
    prices = {t: f.loc[:common] for t, f in prices.items()}
    pd.set_option("display.width", 250)
    latest_rows = []
    for name, h in HORIZONS.items():
        d, cal = build(prices, h)
        f = forecast(d, cal, h, cal[cal >= pd.Timestamp("2013-01-01")][::STEP])
        s, bins = calibration(f)
        f.to_csv(out / "data" / f"prob_{name}.csv", index=False)
        s.to_csv(out / "data" / f"prob_calibration_{name}.csv", index=False)
        bins.to_csv(out / "data" / f"prob_bins_{name}.csv", index=False)
        print(f"\n===== {name} =====")
        print(s.round(3).to_string(index=False))
        latest = forecast(d, cal, h, [cal.max()])
        latest["HorizonName"] = name
        latest_rows.append(latest)
    pd.concat(latest_rows).to_csv(out / "data" / "prob_latest.csv", index=False)
