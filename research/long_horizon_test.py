"""Experiment: can a model say "hold this for N months and it will be up" and be right 80%?

Horizons of 3, 6 and 12 months, prices from 2006 so the test spans 2008, 2020 and 2022.
Walk-forward and purged (each fold trains only on outcomes known before it starts).
The confidence threshold is chosen on an inner validation window, never on the test.
Every number is compared with simply buying every stock ("always up") on the same days.
"""
import _setup  # noqa: F401  (repo root on the import path)
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import daily_US as base
import direction_test as dt
import range_US

HORIZONS = {"3M": 63, "6M": 126, "12M": 252}
TICKERS = tuple(range_US.RANGE_TICKERS.split(","))


def run_horizon(prices, h):
    cfg = base.Config(tickers=TICKERS, horizon=h, train_sessions=1008, validation_sessions=252, min_train=252)
    panel, calendar, price_cols, full_cols = base.build_panel(prices, cfg)
    usable = panel.loc[np.isfinite(panel[full_cols]).all(axis=1)].copy()
    usable["Up"] = (usable.ActualReturn > 0).astype(int)
    first_ok = usable.Date.min()
    start = calendar[calendar.get_loc(first_ok) + 1008 + h + 260]  # room for a purged train + validation
    eval_dates = calendar[calendar >= start]
    rows = []
    for block in range(0, len(eval_dates), 63):
        dates = eval_dates[block:block + 63]
        try:
            train, core, val, _ = base.split_training(usable, dates[0], calendar, cfg)
        except ValueError:
            continue
        test = usable.loc[usable.Date.isin(dates)]
        if test.empty or core.Up.nunique() < 2:
            continue
        for kind in ["Logistic", "GradientBoost"]:
            m = dt.classifier(kind).fit(core[full_cols], core.Up)
            t, val_acc = dt.pick_threshold(m.predict_proba(val[full_cols])[:, 1], val.Up.to_numpy())
            p = dt.classifier(kind).fit(train[full_cols], train.Up).predict_proba(test[full_cols])[:, 1]
            o = test[["Date", "Ticker", "Session", "ActualReturn"]].copy()
            o["Model"], o["ProbUp"], o["Threshold"] = kind, p, t
            o["Call"] = dt.calls(p, t)
            rows.append(o)
    r = pd.concat(rows, ignore_index=True)
    r = r.loc[r.ActualReturn.notna()].copy()
    r["Up"] = r.ActualReturn > 0
    r["Correct"] = np.where(r.Call == 0, np.nan, (r.Call == 1) == r.Up)
    return r


def summarize(r, h):
    out = []
    for kind, g in r.groupby("Model"):
        made = g.loc[g.Call != 0]
        ups = made.loc[made.Call == 1]
        daily = made.groupby("Date").Correct.mean()
        lo, hi = base.daily_block_interval(daily.to_numpy(), h) if len(made) else (np.nan, np.nan)
        out.append({"Model": kind, "Period": f"{g.Date.min().date()}~{g.Date.max().date()}",
            "AlwaysUpPct": 100 * g.Up.mean(), "EveryDayAccPct": 100 * np.mean((g.ProbUp >= .5) == g.Up),
            "CoveragePct": 100 * len(made) / len(g), "ConfidentAccPct": 100 * made.Correct.mean() if len(made) else np.nan,
            "CI95": f"{100 * lo:.0f}~{100 * hi:.0f}", "AlwaysUpOnSameDaysPct": 100 * made.Up.mean() if len(made) else np.nan,
            "UpCalls": len(ups), "UpCallAccPct": 100 * ups.Up.mean() if len(ups) else np.nan,
            "DownCalls": int((made.Call == -1).sum()),
            "IndependentPeriods": round(g.Date.nunique() / h, 1)})
    return pd.DataFrame(out)


def by_year(r):
    g = r.loc[r.Model == "Logistic"].copy()
    g["Year"] = g.Date.dt.year
    made = g.loc[g.Call == 1]
    a = g.groupby("Year").Up.mean().mul(100).rename("AlwaysUpPct")
    b = made.groupby("Year").Up.mean().mul(100).rename("ModelUpCallAccPct")
    c = (made.groupby("Year").size() / g.groupby("Year").size() * 100).rename("UpCallCoveragePct")
    return pd.concat([a, b, c], axis=1).round(1)


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else _setup.out_dir("long_horizon")
    (out / "data").mkdir(parents=True, exist_ok=True)
    loader = base.Config(tickers=TICKERS, start="2006-01-01", output=str(out))
    prices = base.load_prices(loader)
    common = min(f.dropna(subset=["Close"]).index.max() for f in prices.values())
    prices = {t: f.loc[:common] for t, f in prices.items()}
    pd.set_option("display.width", 250)
    report = {}
    for name, h in HORIZONS.items():
        r = run_horizon(prices, h)
        r.to_csv(out / "data" / f"long_{name}.csv", index=False)
        s = summarize(r, h)
        y = by_year(r)
        report[name] = {"summary": s.round(1).to_dict("records"), "by_year": y.reset_index().to_dict("records")}
        print(f"\n===== {name} ({h} sessions) =====")
        print(s.round(1).to_string(index=False))
        print(y.to_string())
    (out / "long_summary.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
