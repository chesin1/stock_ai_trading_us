"""Experiment: can a model call 1-month up/down at 80% when it only speaks when confident?

Compares a shared model, a shared model with each stock's own sector indicators, and a
separate model per stock. Walk-forward and purged like daily_US.py: each fold trains only
on outcomes known before it starts. The confidence threshold is chosen on an inner
validation window (target 80% accuracy), never on the forward test. Results come with
coverage, the "always up" baseline on the same cases, and a date-block bootstrap
interval, because daily 21-session labels overlap heavily.
"""
from __future__ import annotations

import _setup  # noqa: F401  (repo root on the import path)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import daily_US as base
import range_US

THRESHOLDS = np.round(np.arange(0.50, 0.86, 0.01), 2)
TARGET_ACCURACY = 0.80
MIN_VAL_CALLS = 40

# Each stock's own driver: its sector / industry ETF.
SECTOR = {"AAPL": "XLK", "MSFT": "IGV", "ADBE": "IGV", "CRM": "IGV", "NOW": "IGV",
    "NVDA": "SOXX", "AMD": "SOXX", "AVGO": "SOXX", "ASML": "SOXX", "SMCI": "SOXX", "CDNS": "SOXX",
    "GOOGL": "XLC", "META": "XLC", "NFLX": "XLC", "AMZN": "XLY", "TSLA": "XLY",
    "JPM": "XLF", "BRK-B": "XLF", "MSCI": "XLF", "COST": "XLP"}
RATES = "^TNX"  # 10-year Treasury yield


def classifier(kind):
    if kind == "Logistic":
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=2000))
    return HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=7, min_samples_leaf=50,
        l2_regularization=10, learning_rate=0.05, random_state=42)


def calls(p, t):
    """+1 = calls up, -1 = calls down, 0 = abstain."""
    return np.where(p >= t, 1, np.where(p <= 1 - t, -1, 0))


def pick_threshold(p_val, y_val, min_calls=MIN_VAL_CALLS):
    """Smallest threshold whose validation accuracy on its calls reaches the target."""
    best = None
    for t in THRESHOLDS:
        c = calls(p_val, t)
        made = c != 0
        if made.sum() < min_calls:
            break
        acc = np.mean((c[made] == 1) == y_val[made])
        if acc >= TARGET_ACCURACY:
            return t, acc
        if best is None or acc > best[1]:
            best = (t, acc)
    return best if best else (0.85, np.nan)


def add_sector_features(panel, prices, calendar):
    """Per-row features from the stock's own sector ETF and rates, known at that close."""
    feats = {}
    for etf in sorted(set(SECTOR.values())):
        f = base.technical_features(prices[etf].reindex(calendar))
        feats[etf] = f[["ret5", "ret21", "ret63", "vol21", "ma21"]]
    tnx = prices[RATES].Close.reindex(calendar)
    rates = pd.DataFrame({"rate_level": tnx / 100, "rate_chg21": (tnx - tnx.shift(21)) / 100}, index=calendar)
    out = []
    for ticker, g in panel.groupby("Ticker", sort=False):
        s = feats[SECTOR[ticker]].reindex(g.Date).add_prefix("sec_").reset_index(drop=True)
        g = g.reset_index(drop=True).join(s)
        stock_r = prices[ticker].Close.reindex(calendar).pct_change(fill_method=None)
        sec_r = prices[SECTOR[ticker]].Close.reindex(calendar).pct_change(fill_method=None)
        corr = stock_r.rolling(63).corr(sec_r)
        beta = stock_r.rolling(63).cov(sec_r) / sec_r.rolling(63).var()
        g["sec_corr63"] = corr.reindex(g.Date).to_numpy()
        g["sec_beta63"] = beta.reindex(g.Date).to_numpy()
        g["rel_ret21"] = g.ret21 - g.sec_ret21   # stronger / weaker than its sector
        g["rel_ret63"] = g.ret63 - g.sec_ret63
        g = g.join(rates.reindex(g.Date).reset_index(drop=True))
        out.append(g)
    panel = pd.concat(out, ignore_index=True).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    cols = [c for c in panel if c.startswith(("sec_", "rel_", "rate_"))]
    return panel, cols


def run(tickers, backtest, out):
    etfs = sorted(set(SECTOR.values())) + [RATES]
    loader = base.Config(tickers=tuple(tickers) + tuple(etfs), output=out)
    Path(out, "data").mkdir(parents=True, exist_ok=True)
    prices = base.load_prices(loader)
    common = min(prices[t].dropna(subset=["Close"]).index.max() for t in prices)
    prices = {t: f.loc[:common] for t, f in prices.items()}
    bcfg = base.Config(tickers=tuple(tickers), train_sessions=1008, validation_sessions=126)
    panel, calendar, price_cols, full_cols = base.build_panel(prices, bcfg)
    panel, sector_cols = add_sector_features(panel, prices, calendar)
    dummies = [c for c in price_cols if c.startswith("stock_")]
    context = [c for c in full_cols if c.startswith("ctx_")]
    own = [c for c in price_cols if c not in dummies] + context + sector_cols
    variants = {  # name: (features, one model per stock?)
        "1_Shared": (full_cols, False),
        "2_Shared+Sector": (full_cols + sector_cols, False),
        "3_PerStock+Sector": (own, True),
    }
    usable = panel.loc[np.isfinite(panel[full_cols + sector_cols]).all(axis=1)].copy()
    usable["Up"] = (usable.ActualReturn > 0).astype(int)
    rows = []
    eval_dates = calendar[-backtest:]
    for block in range(0, len(eval_dates), 21):
        dates = eval_dates[block:block + 21]
        train, core, val, _ = base.split_training(usable, dates[0], calendar, bcfg)
        test = usable.loc[usable.Date.isin(dates)]
        if test.empty:
            continue
        for variant, (cols, per_stock) in variants.items():
            for kind in ["Logistic", "GradientBoost"]:
                groups = [(t, test.Ticker == t, core.Ticker == t, val.Ticker == t, train.Ticker == t) for t in test.Ticker.unique()] \
                    if per_stock else [(None, slice(None), slice(None), slice(None), slice(None))]
                for ticker, ti, ci, vi, tri in groups:
                    tt, cc, vv, tr = test.loc[ti], core.loc[ci], val.loc[vi], train.loc[tri]
                    if cc.Up.nunique() < 2 or tr.Up.nunique() < 2:
                        continue
                    m = classifier(kind).fit(cc[cols], cc.Up)
                    t, val_acc = pick_threshold(m.predict_proba(vv[cols])[:, 1], vv.Up.to_numpy(),
                        min_calls=MIN_VAL_CALLS // 4 if per_stock else MIN_VAL_CALLS)
                    p = classifier(kind).fit(tr[cols], tr.Up).predict_proba(tt[cols])[:, 1]
                    o = tt[["Date", "Ticker", "Session", "ActualReturn"]].copy()
                    o["Variant"], o["Model"], o["ProbUp"], o["Threshold"], o["ValAcc"] = variant, kind, p, t, val_acc
                    o["Call"] = calls(p, t)
                    rows.append(o)
        print("fold", dates[0].date(), flush=True)
    r = pd.concat(rows, ignore_index=True)
    r = r.loc[r.ActualReturn.notna()].copy()
    r["Up"] = r.ActualReturn > 0
    r["Correct"] = np.where(r.Call == 0, np.nan, (r.Call == 1) == r.Up)
    return r


def summarize(r):
    rows = []
    for (variant, kind), g in r.groupby(["Variant", "Model"]):
        made = g.loc[g.Call != 0]
        daily = made.groupby("Date").Correct.mean()
        lo, hi = base.daily_block_interval(daily.to_numpy(), 21) if len(made) else (np.nan, np.nan)
        spaced = made.loc[(made.Session - g.Session.min()) % 21 == 0]
        conf = (g.ProbUp - .5).abs()
        top = g.loc[conf >= conf.quantile(.9)]
        rows.append({"Variant": variant, "Model": kind,
            "EveryDayAcc": 100 * np.mean((g.ProbUp >= .5) == g.Up), "AlwaysUpAcc": 100 * g.Up.mean(),
            "Calls": len(made), "CoveragePct": 100 * len(made) / len(g),
            "ConfidentAcc": 100 * made.Correct.mean() if len(made) else np.nan,
            "CI95Low": 100 * lo, "CI95High": 100 * hi,
            "AlwaysUpOnSameCases": 100 * made.Up.mean() if len(made) else np.nan,
            "CallsUpPct": 100 * (made.Call == 1).mean() if len(made) else np.nan,
            "NonOverlapCalls": len(spaced), "NonOverlapAcc": 100 * spaced.Correct.mean() if len(spaced) else np.nan,
            "Top10ConfAcc_posthoc": 100 * np.mean((top.ProbUp >= .5) == top.Up)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backtest", type=int, default=756)
    ap.add_argument("--output", default=str(_setup.out_dir("direction_1m")))
    a = ap.parse_args()
    results = run(range_US.RANGE_TICKERS.split(","), a.backtest, a.output)
    results.to_csv(Path(a.output, "data", "direction_predictions.csv"), index=False)
    s = summarize(results)
    s.to_csv(Path(a.output, "direction_summary.csv"), index=False)
    pd.set_option("display.width", 250)
    print(s.round(1).to_string(index=False))
