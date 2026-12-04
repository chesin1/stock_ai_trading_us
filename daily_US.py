"""US stock AI forecasts with an honest, verifiable public record.

Run (from the repository root):
  python daily_US.py                 # the full site: AI picks, up/down forecasts, ranges, probabilities -> index.html
  python daily_US.py --demo          # same pipeline on synthetic data (never real performance)
  python daily_US.py --legacy        # the original 1-day/20-day return model and trading simulation -> report.html

What changed and why (details in README.md and research/RESULTS.md):
  The original model tried to predict exact returns 1 and 20 days ahead and trade on them.
  Walk-forward checks showed its forecasts had ~0 correlation with what happened and did worse
  than "no change". The default run now publishes what could be verified instead:
    picks_US.py      monthly AI top 5 of the 20 largest US companies, recorded before trading, scored vs Nasdaq-100
    direction_US.py  up/down in 1/3/6/9/12 months from 3 models, compared with "always up", with calibration
    range_US.py      calibrated 50%/90% price ranges and the page itself
    prob_US.py       chances of rising, of +10/+20% gains and -10/-20% losses
  This file keeps the shared building blocks (price loading, features, walk-forward panel) used by all of them.

All internal returns are fractions; percentages are presentation only.
Historical prices are split-adjusted Yahoo price series, excluding reinvested dividends.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta
from html import escape
import json
import logging
import math
import os
from pathlib import Path
import shutil
import tempfile
from zoneinfo import ZoneInfo

# Limit native worker pools before importing numerical libraries.
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parent / "cache" / "matplotlib"))
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

LOG = logging.getLogger("monthly_forecast")
DEFAULT_TICKERS = "AAPL,MSFT,NVDA,AMZN,GOOGL"
CONTEXT = ["SPY", "QQQ", "TLT", "UUP", "^VIX"]
PRICE_FEATURES = ["ret1", "ret5", "ret21", "ret63", "gap", "range", "ma5", "ma21", "ma63", "vol21", "vol63", "rsi", "macd", "volume_ratio"]


@dataclass
class Config:
    tickers: tuple[str, ...] = tuple(DEFAULT_TICKERS.split(","))
    start: str = "2019-01-01"
    horizon: int = 21
    backtest_sessions: int = 252
    retrain_every: int = 21
    train_sessions: int = 1008
    validation_sessions: int = 84
    min_train: int = 252
    tolerance: float = 0.05
    initial_capital: float = 10000
    fee_bps: float = 5
    slippage_bps: float = 5
    top_k: int = 4
    buy_threshold: float = 0.02
    chart_sessions: int = 120
    lstm: bool = False
    epochs: int = 20
    sequence_length: int = 20
    demo: bool = False
    offline: bool = False
    macro_csv: str | None = None
    output: str = "output"


def hit_within_band(actual_return, predicted_return, tolerance=0.05):
    """The user's definition: actual within +/-5% of the predicted price."""
    a, p = np.asarray(actual_return), np.asarray(predicted_return)
    with np.errstate(divide="ignore", invalid="ignore"):
        error = np.abs((1 + a) / (1 + p) - 1)
    return np.isfinite(a) & np.isfinite(p) & (p > -1) & (error <= tolerance + 1e-12)


def completed_session_cutoff(now=None):
    """Conservatively exclude today's US bar until 17:00 New York time."""
    now = now or datetime.now(ZoneInfo("America/New_York"))
    now = now.astimezone(ZoneInfo("America/New_York"))
    day = now.date() if now.hour >= 17 else now.date() - timedelta(days=1)
    return pd.Timestamp(day)


def clean_price_frame(frame, ticker):
    """Quarantine structural errors, flag plausible extremes, never trim true returns."""
    frame = frame.copy()
    events = []
    columns = ["Open", "High", "Low", "Close", "Volume"]
    frame = frame[columns]
    frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
    for col in columns:
        frame[col] = pd.to_numeric(frame[col], errors="coerce")
    duplicated = frame.index[frame.index.duplicated(keep=False)].unique()
    conflicts = []
    for date in duplicated:
        different = len(frame.loc[[date]].drop_duplicates()) > 1
        events.append({"Ticker": ticker, "Date": date, "Issue": "conflicting_duplicate" if different else "identical_duplicate", "Action": "quarantine" if different else "keep_one"})
        if different:
            conflicts.append(date)
    frame = frame.loc[~frame.index.duplicated(keep="last")].sort_index()
    frame.loc[conflicts, columns] = np.nan
    values = frame[columns].to_numpy(dtype=float)
    bad = ~np.isfinite(values).all(axis=1)
    bad |= (frame[["Open", "High", "Low", "Close"]] <= 0).any(axis=1).to_numpy()
    bad |= (frame.Volume < 0).to_numpy()
    bad |= (frame.High < frame[["Open", "Close", "Low"]].max(axis=1)).to_numpy()
    bad |= (frame.Low > frame[["Open", "Close", "High"]].min(axis=1)).to_numpy()
    for date in frame.index[bad]:
        events.append({"Ticker": ticker, "Date": date, "Issue": "invalid_or_missing_OHLCV", "Action": "quarantine"})
    frame.loc[bad, columns] = np.nan
    ret = frame.Close.pct_change(fill_method=None)
    volume_ratio = frame.Volume / frame.Volume.shift(1).replace(0, np.nan)
    extreme = (ret.abs() > .35) | (volume_ratio > 20)
    for date in frame.index[extreme]:
        events.append({"Ticker": ticker, "Date": date, "Issue": "extreme_move_review_split_or_event", "Action": "retain_and_flag"})
    return frame, events


def load_prices(cfg: Config):
    symbols = list(dict.fromkeys([*cfg.tickers, *CONTEXT]))
    cache = Path("cache")
    cache.mkdir(exist_ok=True)
    price_cache = cache / "price_only"
    price_cache.mkdir(exist_ok=True)
    if cfg.demo:
        result = synthetic_prices(symbols)
        pd.DataFrame(columns=["Ticker", "Date", "Issue", "Action"]).to_csv(Path(cfg.output) / "data" / "data_quality.csv", index=False)
        return result
    if not cfg.offline:
        import yfinance as yf
        import certifi
        from curl_cffi import requests as curl_requests
        yf.set_tz_cache_location(str(cache / "yfinance"))
        modern_errors = hasattr(yf, "config") and hasattr(yf.config, "debug")
        if modern_errors:
            yf.config.debug.hide_exceptions = False
        # libcurl on Windows may fail when the CA bundle's path contains Korean.
        # Copy the same trusted CA bundle to a temporary ASCII path; TLS stays enabled.
        certificate = Path(certifi.where())
        if os.name == "nt" and not str(certificate).isascii():
            cert_folder = Path(tempfile.gettempdir()) / "monthly_stock_forecast"
            cert_folder.mkdir(exist_ok=True)
            destination = cert_folder / "cacert.pem"
            shutil.copyfile(certificate, destination)
            certificate = destination
        session = curl_requests.Session(impersonate="chrome", verify=str(certificate))
    result = {}
    quality = []
    for ticker in symbols:
        path = price_cache / (ticker.replace("^", "index_") + ".csv")
        if cfg.offline:
            if not path.exists():
                raise FileNotFoundError(f"Offline cache missing: {path}")
            frame = pd.read_csv(path, index_col=0, parse_dates=True)
        else:
            frame = pd.DataFrame()
            last_error = None
            for _ in range(2):
                try:
                    options = {} if modern_errors else {"raise_errors": True}
                    frame = yf.Ticker(ticker, session=session).history(start=cfg.start, auto_adjust=False, actions=False, **options)
                    if not frame.empty:
                        break
                except Exception as exc:
                    last_error = exc
            if frame.empty:
                raise RuntimeError(f"Price download failed for {ticker}: {last_error}. No silent cache fallback.")
        frame.index = pd.DatetimeIndex(frame.index).tz_localize(None).normalize()
        frame = frame.loc[(frame.index <= completed_session_cutoff()) & (frame.index >= pd.Timestamp(cfg.start))]
        if not cfg.offline:
            # Preserve downloaded evidence before quarantine. No silent replacement.
            frame.to_csv(path, index_label="Date")
        frame, issues = clean_price_frame(frame, ticker)
        quality.extend(issues)
        if frame.empty:
            raise ValueError(f"No completed sessions for {ticker}")
        result[ticker] = frame
        LOG.info("Loaded %-6s %d rows through %s", ticker, len(frame), frame.index.max().date())
    pd.DataFrame(quality, columns=["Ticker", "Date", "Issue", "Action"]).to_csv(Path(cfg.output) / "data" / "data_quality.csv", index=False, encoding="utf-8-sig")
    return result


def synthetic_prices(symbols, sessions=850):
    """Seeded artificial data to verify the pipeline; never represents actual returns."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range(end=completed_session_cutoff(), periods=sessions)
    market = rng.normal(0.0003, 0.011, sessions)
    result = {}
    for i, symbol in enumerate(symbols):
        ret = market * (0.5 + (i % 5) / 5) + rng.normal(0.0001, 0.008 + (i % 4) * 0.003, sessions)
        close = (60 + i * 12) * np.exp(np.cumsum(ret))
        previous = np.r_[close[0], close[:-1]]
        open_ = previous * np.exp(ret * 0.35 + rng.normal(0, 0.002, sessions))
        result[symbol] = pd.DataFrame({"Open": open_, "High": np.maximum(open_, close) * 1.006,
            "Low": np.minimum(open_, close) * 0.994, "Close": close,
            "Volume": rng.integers(1000000, 15000000, sessions)}, index=dates)
    return result


def technical_features(prices):
    c, v = prices.Close, prices.Volume.astype(float)
    r = c.pct_change(fill_method=None)
    out = pd.DataFrame(index=prices.index)
    for n in [1, 5, 21, 63]:
        out[f"ret{n}"] = c.pct_change(n, fill_method=None)
    out["gap"] = prices.Open / c.shift(1) - 1
    out["range"] = prices.High / prices.Low - 1
    for n in [5, 21, 63]:
        out[f"ma{n}"] = c / c.rolling(n).mean() - 1
    for n in [21, 63]:
        out[f"vol{n}"] = r.rolling(n).std()
    delta = c.diff()
    up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    down = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    out["rsi"] = (up / (up + down).replace(0, np.nan)).fillna(0.5) - 0.5
    out["macd"] = (c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()) / c
    out["volume_ratio"] = np.log(v.replace(0, np.nan) / v.rolling(21).mean())
    out["mean_daily_return"] = r.rolling(63).mean()
    return out.replace([np.inf, -np.inf], np.nan)


def attach_point_in_time_macro(panel, csv_path):
    """Optional WIDE release-event CSV: AvailableAt (offset required), macro_*.

    Supply original publication timestamps and the values known at those timestamps.
    Later revisions must have their own later AvailableAt. No fabricated release lags.
    """
    macro = pd.read_csv(csv_path)
    columns = [c for c in macro if c.startswith("macro_")]
    if "AvailableAt" not in macro or not columns:
        raise ValueError("Macro CSV requires AvailableAt and macro_* columns")
    if not macro.AvailableAt.astype(str).str.contains(r"(?:Z|[+-]\d{2}:?\d{2})$", regex=True).all():
        raise ValueError("AvailableAt must include a timezone offset or Z")
    macro["AvailableAt"] = pd.to_datetime(macro.AvailableAt, utc=True)
    macro = macro.sort_values("AvailableAt")
    macro[columns] = macro[columns].apply(pd.to_numeric, errors="raise").ffill()
    if macro.AvailableAt.duplicated().any():
        raise ValueError("Combine releases with identical AvailableAt into one wide row")
    panel = panel.copy()
    panel["DecisionAt"] = (panel.Date + pd.Timedelta(hours=17)).dt.tz_localize("America/New_York").dt.tz_convert("UTC")
    merged = pd.merge_asof(panel.sort_values("DecisionAt"), macro, left_on="DecisionAt", right_on="AvailableAt", direction="backward")
    return merged.drop(columns=["DecisionAt", "AvailableAt"]).sort_values(["Ticker", "Date"]).reset_index(drop=True), columns


def build_panel(prices, cfg):
    calendar = prices["SPY"].index
    context = pd.DataFrame(index=calendar)
    for symbol in CONTEXT:
        f = technical_features(prices[symbol].reindex(calendar))
        for column in ["ret1", "ret21", "ret63", "vol21"]:
            context[f"ctx_{symbol}_{column}"] = f[column]
    spy = technical_features(prices["SPY"].reindex(calendar))
    context["Regime"] = np.where(spy.ret63 >= 0, "Up", "Down") + np.where(spy.vol21 * np.sqrt(252) > 0.25, " / high vol", " / normal vol")
    frames = []
    for ticker in cfg.tickers:
        p = prices[ticker].reindex(calendar)
        f = technical_features(p)
        f["Close"], f["Open"] = p.Close, p.Open
        f["ActualReturn"] = p.Close.shift(-cfg.horizon) / p.Close - 1
        f["TargetDate"] = pd.Series(calendar, index=calendar).shift(-cfg.horizon)
        f["Date"], f["Ticker"], f["Session"] = calendar, ticker, np.arange(len(calendar))
        f = f.join(context)
        frames.append(f.reset_index(drop=True))
    panel = pd.concat(frames, ignore_index=True).sort_values(["Ticker", "Date"]).reset_index(drop=True)
    macro_cols = []
    if cfg.macro_csv:
        panel, macro_cols = attach_point_in_time_macro(panel, cfg.macro_csv)
    ticker_features = []
    for ticker in cfg.tickers:
        column = "stock_" + ticker
        panel[column] = (panel.Ticker == ticker).astype(float)
        ticker_features.append(column)
    price_cols = PRICE_FEATURES + ticker_features
    full_cols = price_cols + list(context.columns.drop("Regime")) + macro_cols
    return panel, calendar, price_cols, full_cols


def regression_model(loss="absolute_error"):
    return HistGradientBoostingRegressor(loss=loss, max_iter=100, max_leaf_nodes=7,
        min_samples_leaf=30, l2_regularization=10, learning_rate=0.05,
        early_stopping=False, random_state=42)


def selection_score(y, p, tolerance):
    return (float(np.mean(hit_within_band(y, p, tolerance))), -float(np.mean(np.abs(np.asarray(y) - np.asarray(p)))))


def split_training(panel, first_date, calendar, cfg):
    """Purge labels whose outcome was not yet known at either fitting cutoff."""
    start_i = max(0, calendar.get_loc(first_date) - cfg.train_sessions)
    train = panel.loc[(panel.Date >= calendar[start_i]) & (panel.Date < first_date)
        & (panel.TargetDate < first_date) & panel.ActualReturn.notna()].copy()
    dates = pd.DatetimeIndex(sorted(train.Date.unique()))
    if len(dates) < cfg.min_train:
        raise ValueError(f"Only {len(dates)} known-label training dates before {first_date.date()}; need {cfg.min_train}")
    val_start = dates[-min(cfg.validation_sessions, len(dates) // 3)]
    core = train.loc[train.TargetDate < val_start]
    val = train.loc[train.Date >= val_start]
    if core.Date.nunique() < 80 or val.empty:
        raise ValueError("Insufficient purged chronological training/validation data")
    return train, core, val, val_start


def fit_shared(train, core, val, test, columns, cfg):
    candidates = []
    for loss in ["absolute_error", "squared_error"]:
        model = regression_model(loss).fit(core[columns], core.ActualReturn)
        vp = model.predict(val[columns])
        candidates.append((selection_score(val.ActualReturn, vp, cfg.tolerance), loss, vp))
    _, loss, vp = max(candidates, key=lambda x: x[0])
    model = regression_model(loss).fit(train[columns], train.ActualReturn)
    return model.predict(test[columns]), vp, loss


def fit_hybrid(train, core, val, test, columns, shared_pred, shared_val, loss, cfg):
    """Blend local and shared models using a strictly earlier validation window."""
    prediction = np.array(shared_pred, copy=True)
    val_prediction = np.array(shared_val, copy=True)
    records = []
    # Positional indices are used consistently for predictions and validation arrays.
    for ticker in test.Ticker.unique():
        ti = np.flatnonzero(test.Ticker.to_numpy() == ticker)
        vi = np.flatnonzero(val.Ticker.to_numpy() == ticker)
        tc, tt = core.loc[core.Ticker == ticker], train.loc[train.Ticker == ticker]
        weight = 0.0
        if len(tc) >= cfg.min_train and len(vi) >= 30:
            local = regression_model(loss).fit(tc[columns], tc.ActualReturn)
            local_val = local.predict(val.iloc[vi][columns])
            target = val.iloc[vi].ActualReturn.to_numpy()
            base = selection_score(target, shared_val[vi], cfg.tolerance)
            # Discourage choosing a local model based on one lucky validation result.
            options = []
            for w in [0, 0.25, 0.5, 0.75, 1]:
                blend = (1 - w) * shared_val[vi] + w * local_val
                score = selection_score(target, blend, cfg.tolerance)
                options.append((score, -w, w))
            score, _, chosen = max(options)
            if score[0] >= base[0] + 2 / len(vi) or (score[0] >= base[0] and score[1] > base[1] * 0.98):
                weight = chosen
            if weight:
                local = regression_model(loss).fit(tt[columns], tt.ActualReturn)
                prediction[ti] = (1 - weight) * shared_pred[ti] + weight * local.predict(test.iloc[ti][columns])
                val_prediction[vi] = (1 - weight) * shared_val[vi] + weight * local_val
        records.append({"Ticker": ticker, "LocalWeight": weight, "LocalTrainSamples": len(tt), "ValidationSamples": len(vi)})
    return prediction, val_prediction, records


def tolerance_mode(train, test, columns, neighbors, tolerance):
    """Predict the densest fixed +/-5% price band among similar historical samples.

    A modal interval directly targets the requested hit metric. It is compared out of
    sample and is not assumed to beat regression or the unchanged-price baseline.
    """
    scaler = StandardScaler().fit(train[columns])
    k = min(neighbors, len(train))
    search = NearestNeighbors(n_neighbors=k, algorithm="brute").fit(scaler.transform(train[columns]))
    distances, indexes = search.kneighbors(scaler.transform(test[columns]))
    log_returns = np.log1p(train.ActualReturn.to_numpy())
    lo, hi = np.log1p(-tolerance), np.log1p(tolerance)
    width = hi - lo
    predictions = []
    for distance, idx in zip(distances, indexes):
        outcome = log_returns[idx]
        weight = 1 / (1 + distance)
        order = np.argsort(outcome)
        outcome, weight = outcome[order], weight[order]
        end = np.searchsorted(outcome, outcome + width, side="right")
        cumulative = np.r_[0, np.cumsum(weight)]
        mass = cumulative[end] - cumulative[np.arange(k)]
        best = np.flatnonzero(np.isclose(mass, mass.max()))
        centers = (outcome[best] + outcome[end[best] - 1] - lo - hi) / 2
        center = centers[np.argmin(np.abs(centers - np.median(outcome)))]
        predictions.append(np.expm1(center))
    return np.asarray(predictions)


def fit_tolerance_mode(train, core, val, test, columns, cfg):
    choices = []
    for k in [120, 240]:
        vp = tolerance_mode(core, val, columns, k, cfg.tolerance)
        choices.append((selection_score(val.ActualReturn, vp, cfg.tolerance), k, vp))
    _, k, vp = max(choices, key=lambda item: item[0])
    return tolerance_mode(train, test, columns, k, cfg.tolerance), vp


def make_sequences(panel, columns, length):
    sequences, ids = [], []
    for _, g in panel.groupby("Ticker", sort=False):
        g = g.sort_values("Date")
        x = g[columns].to_numpy(dtype=np.float32)
        for i in range(length - 1, len(g)):
            seq = x[i - length + 1:i + 1]
            if np.isfinite(seq).all() and g.Session.iloc[i] - g.Session.iloc[i - length + 1] == length - 1:
                sequences.append(seq)
                ids.append(g.index[i])
    return np.asarray(sequences, dtype=np.float32), {row_id: i for i, row_id in enumerate(ids)}


def fit_lstm(train, core, val, test, sequences, ids, cfg):
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise RuntimeError("--lstm requires: pip install -r requirements-lstm.txt") from exc
    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(42)
    def rows(frame):
        return sequences[[ids[i] for i in frame.index]]
    x_core, x_val, x_test = rows(core), rows(val), rows(test)
    scale = StandardScaler().fit(x_core.reshape(-1, x_core.shape[-1]))
    def transform(x):
        return scale.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape)
    model = tf.keras.Sequential([tf.keras.layers.Input(shape=x_core.shape[1:]),
        tf.keras.layers.LSTM(24), tf.keras.layers.Dropout(0.2), tf.keras.layers.Dense(1)])
    # Target scaling is learned only on core training data and inverted after inference.
    y_scale = max(float(core.ActualReturn.std()), 1e-4)
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.001, clipnorm=1), loss="huber")
    model.fit(transform(x_core), core.ActualReturn.to_numpy() / y_scale,
        validation_data=(transform(x_val), val.ActualReturn.to_numpy() / y_scale),
        epochs=cfg.epochs, batch_size=64, shuffle=False, verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(patience=3, restore_best_weights=True)])
    # Keep the core-fitted model: validation remains excluded from weight fitting.
    return model.predict(transform(x_test), verbose=0).ravel() * y_scale, model.predict(transform(x_val), verbose=0).ravel() * y_scale


def walk_forward(panel, calendar, price_cols, full_cols, cfg):
    usable = panel.loc[np.isfinite(panel[full_cols]).all(axis=1)].copy()
    sequences = ids = None
    if cfg.lstm:
        sequences, ids = make_sequences(panel, full_cols, cfg.sequence_length)
        usable = usable.loc[usable.index.isin(ids)]
    evaluation_dates = calendar[-cfg.backtest_sessions:]
    predictions, audits, weights = [], [], []
    for block in range(0, len(evaluation_dates), cfg.retrain_every):
        dates = evaluation_dates[block:block + cfg.retrain_every]
        first = dates[0]
        train, core, val, val_start = split_training(usable, first, calendar, cfg)
        test = usable.loc[usable.Date.isin(dates)].copy()
        if test.empty:
            continue
        LOG.info("Fold %s: train=%d, validation=%d, predict=%d", first.date(), len(core), len(val), len(test))
        shared, sv, loss = fit_shared(train, core, val, test, full_cols, cfg)
        price, pv, _ = fit_shared(train, core, val, test, price_cols, cfg)
        hybrid, hv, details = fit_hybrid(train, core, val, test, full_cols, shared, sv, loss, cfg)
        models = {"Shared": (shared, sv), "PriceOnly": (price, pv), "Hybrid": (hybrid, hv),
            "NoChange": (np.zeros(len(test)), np.zeros(len(val))),
            "RecentMean": (test.mean_daily_return.to_numpy() * cfg.horizon, val.mean_daily_return.to_numpy() * cfg.horizon)}
        models["ToleranceMode"] = fit_tolerance_mode(train, core, val, test, full_cols, cfg)
        if cfg.lstm:
            models["LSTM"] = fit_lstm(train, core, val, test, sequences, ids, cfg)
        for detail in details:
            weights.append({"FoldStart": first, **detail})
        for name, (pred, val_pred) in models.items():
            output = test[["Date", "Ticker", "Session", "TargetDate", "Close", "ActualReturn", "Regime"]].copy()
            output["Model"], output["PredictedReturn"], output["FoldStart"] = name, pred, first
            output["PredictedPrice"] = output.Close * (1 + output.PredictedReturn)
            output["ActualPrice"] = output.Close * (1 + output.ActualReturn)
            # Per-ticker historical residual bands and validation hit rates; no promise of future coverage.
            for ticker, g in val.groupby("Ticker"):
                vi = np.flatnonzero(val.Ticker.to_numpy() == ticker)
                relative_error = (1 + g.ActualReturn.to_numpy()) / (1 + val_pred[vi]) - 1
                relative_error = relative_error[np.isfinite(relative_error)]
                q = float(np.quantile(np.abs(relative_error), 0.8)) if len(relative_error) else np.nan
                select = output.Ticker == ticker
                output.loc[select, "ValidationWithin5"] = np.mean(hit_within_band(g.ActualReturn, val_pred[vi], cfg.tolerance))
                output.loc[select, "ValidationSamples"] = len(vi)
                output.loc[select, "ResidualBand80"] = q
            predictions.append(output)
        audits.append({"FoldStart": first, "CoreMaxTarget": core.TargetDate.max(), "ValidationStart": val_start,
            "FitMaxTarget": train.TargetDate.max(), "TrainRows": len(train), "Loss": loss})
    if not predictions:
        raise ValueError("No predictions. Check data freshness, warm-up, and optional macro coverage.")
    result = pd.concat(predictions, ignore_index=True)
    result["Status"] = np.select([result.ActualReturn.notna(), result.TargetDate.isna()], ["Evaluated", "Pending"], default="MissingOutcome")
    result["Within5"] = pd.array(np.where(result.ActualReturn.notna(), hit_within_band(result.ActualReturn, result.PredictedReturn, cfg.tolerance), None), dtype="boolean")
    return result, pd.DataFrame(audits), pd.DataFrame(weights)


def daily_block_interval(values, block_size=21, repeats=500):
    """Circular moving-block bootstrap over daily cross-sectional average scores."""
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if len(a) < max(2 * block_size, 30):
        return np.nan, np.nan
    rng = np.random.default_rng(42)
    means = []
    for _ in range(repeats):
        starts = rng.integers(0, len(a), size=math.ceil(len(a) / block_size))
        index = ((starts[:, None] + np.arange(block_size)) % len(a)).ravel()[:len(a)]
        means.append(a[index].mean())
    return tuple(np.quantile(means, [0.025, 0.975]))


def metrics_for(g, cfg):
    y, p = g.ActualReturn.to_numpy(), g.PredictedReturn.to_numpy()
    hits = hit_within_band(y, p, cfg.tolerance)
    return {"Samples": len(g), "Within5Pct": 100 * hits.mean(),
        "DirectionPct": 100 * np.mean(np.sign(y) == np.sign(p)),
        "AlwaysUpPct": 100 * np.mean(y > 0), "ReturnMAE_pp": 100 * np.mean(np.abs(y - p)),
        "PriceMAPE_pct": 100 * np.mean(np.abs((1 + p) / (1 + y) - 1)),
        "NoChangeWithin5Pct": 100 * np.mean(hit_within_band(y, np.zeros(len(y)), cfg.tolerance)),
        "RadiusFor90Pct": 100 * np.quantile(np.abs((1 + y) / (1 + p) - 1), .9)}


def evaluate(predictions, cfg):
    valid = predictions.loc[predictions.Status == "Evaluated"].copy()
    if valid.empty:
        raise ValueError("No matured predictions; increase --backtest-sessions")
    rows, rank_rows, selective_rows = [], [], []
    first_session = valid.Session.min()
    for model, g in valid.groupby("Model"):
        daily = g.groupby("Date").Within5.mean().astype(float)
        low, high = daily_block_interval(daily, cfg.horizon)
        spaced = g.loc[(g.Session - first_session) % cfg.horizon == 0]
        row = {"Model": model, **metrics_for(g, cfg), "Hit95LowPct": 100 * low, "Hit95HighPct": 100 * high,
            "NonOverlapSamples": len(spaced), "NonOverlapWithin5Pct": metrics_for(spaced, cfg)["Within5Pct"] if len(spaced) else np.nan,
            "NonOverlapDateCount": spaced.Date.nunique()}
        ics = []
        for date, day in g.groupby("Date"):
            if len(day) >= 4 and day.PredictedReturn.nunique() > 1 and day.ActualReturn.nunique() > 1:
                ic = day.PredictedReturn.rank().corr(day.ActualReturn.rank())
                ics.append(ic)
                rank = day.PredictedReturn.rank(pct=True)
                rank_rows.append({"Model": model, "Date": date, "RankIC": ic,
                    "TopMinusBottom_pp": 100 * (day.loc[rank > 0.75, "ActualReturn"].mean() - day.loc[rank <= 0.25, "ActualReturn"].mean())})
        row["MeanRankIC"] = np.mean(ics) if ics else np.nan
        rows.append(row)
        for threshold in [0.7, 0.8, 0.9]:
            selected = g.loc[(g.ValidationWithin5 >= threshold) & (g.ValidationSamples >= 30)]
            selective_rows.append({"Model": model, "HistoricalThresholdPct": threshold * 100,
                "SelectedSamples": len(selected), "SelectedDates": selected.Date.nunique(),
                "CoveragePct": 100 * len(selected) / len(g),
                "FutureWithin5Pct": metrics_for(selected, cfg)["Within5Pct"] if len(selected) else np.nan})
    groups = []
    valid["Year"] = valid.Date.dt.year
    for field in ["Ticker", "Year", "Regime"]:
        for (model, name), g in valid.groupby(["Model", field]):
            groups.append({"Model": model, "GroupType": field, "Group": str(name), **metrics_for(g, cfg)})
    return pd.DataFrame(rows), pd.DataFrame(groups), pd.DataFrame(rank_rows), pd.DataFrame(selective_rows)


def compare_baseline(predictions, cfg):
    """Paired daily differences retain same-day stock correlation and label overlap."""
    rows = []
    for model, g in predictions.loc[predictions.Status == "Evaluated"].groupby("Model"):
        actual = g.ActualReturn.to_numpy()
        predicted = g.PredictedReturn.to_numpy()
        delta = hit_within_band(actual, predicted, cfg.tolerance).astype(float) - hit_within_band(actual, np.zeros(len(g)), cfg.tolerance).astype(float)
        day = pd.Series(delta, index=g.Date).groupby(level=0).mean()
        low, high = daily_block_interval(day, cfg.horizon)
        rows.append({"Model": model, "HitImprovement_pp": 100 * delta.mean(),
            "Paired95Low_pp": 100 * low, "Paired95High_pp": 100 * high,
            "PositiveLowerBound": bool(low > 0) if np.isfinite(low) else False})
    return pd.DataFrame(rows)


def simulate(predictions, prices, calendar, cfg):
    """Research portfolio: fractional split-adjusted units, no dividends, trade t+1 open.

    Rebalance every horizon sessions. All strategies share the same session calendar.
    Missing quotes stop the run; no invented fills. Equity is recorded every day.
    """
    models = [m for m in predictions.Model.unique() if m not in ["NoChange", "RecentMean"]]
    first = predictions.Date.min()
    dates = calendar[calendar >= first]
    cost_rate = (cfg.fee_bps + cfg.slippage_bps) / 10000
    history, trades = [], []
    for model in models:
        cash, holdings = cfg.initial_capital, {}
        signals = {date: g for date, g in predictions.loc[predictions.Model == model].groupby("Date")}
        for i, date in enumerate(dates):
            quotes = {t: prices[t].reindex(calendar).loc[date] for t in cfg.tickers}
            if any(not np.isfinite(quotes[t].Close) for t in holdings):
                raise ValueError(f"Missing held-stock close on {date.date()}; refusing invented valuation")
            # i=0 has no prior out-of-sample signal and therefore stays in cash.
            if i > 0 and (i - 1) % cfg.horizon == 0:
                signal_date = dates[i - 1]
                day = signals.get(signal_date, pd.DataFrame())
                chosen = day.loc[day.PredictedReturn > cfg.buy_threshold].nlargest(cfg.top_k, "PredictedReturn") if not day.empty else day
                targets = list(chosen.Ticker) if not chosen.empty else []
                needed = set(holdings) | set(targets)
                if any(not np.isfinite(quotes[t].Open) or quotes[t].Open <= 0 for t in needed):
                    raise ValueError(f"Missing opening quote on {date.date()}; cannot simulate execution")
                open_equity = cash + sum(units * quotes[t].Open for t, units in holdings.items())
                # Budget reserves the maximum one-way cost of the target purchases.
                target_value = open_equity / (1 + 2 * cost_rate) / max(len(targets), 1)
                desired = {t: target_value / quotes[t].Open for t in targets}
                deltas = {t: desired.get(t, 0) - holdings.get(t, 0) for t in needed}
                for side in ["SELL", "BUY"]:
                    for ticker, delta in sorted(deltas.items()):
                        if (side == "SELL" and delta >= -1e-10) or (side == "BUY" and delta <= 1e-10):
                            continue
                        units = abs(delta)
                        price = float(quotes[ticker].Open)
                        if side == "BUY":
                            units = min(units, max(0, cash) / (price * (1 + cost_rate)))
                        notional = units * price
                        cost = notional * cost_rate
                        cash += notional - cost if side == "SELL" else -notional - cost
                        holdings[ticker] = holdings.get(ticker, 0) + (units if side == "BUY" else -units)
                        if holdings[ticker] < 1e-9:
                            holdings.pop(ticker, None)
                        trades.append({"Model": model, "SignalDate": signal_date, "Date": date, "Ticker": ticker,
                            "Side": side, "AdjustedUnits": units, "AdjustedOpen": price, "Cost": cost, "CashAfter": cash})
                if cash < -1e-6:
                    raise AssertionError("Negative cash")
            equity = cash + sum(units * quotes[t].Close for t, units in holdings.items())
            history.append({"Model": model, "Date": date, "Equity": equity, "Cash": cash, "Holdings": len(holdings)})
    # Buy/hold SPY starts at the same first eligible opening execution as strategies.
    spy = prices["SPY"].reindex(dates)
    if len(dates) > 1:
        units = cfg.initial_capital / (spy.Open.iloc[1] * (1 + cost_rate))
        for i, date in enumerate(dates):
            history.append({"Model": "SPY buy/hold", "Date": date, "Equity": cfg.initial_capital if i == 0 else units * spy.Close.iloc[i], "Cash": 0, "Holdings": int(i > 0)})
    history = pd.DataFrame(history)
    summary = []
    for model, g in history.groupby("Model"):
        eq = g.Equity.to_numpy()
        daily = pd.Series(eq).pct_change().dropna()
        summary.append({"Model": model, "TotalReturnPct": 100 * (eq[-1] / cfg.initial_capital - 1),
            "MaxDrawdownPct": 100 * np.min(eq / np.maximum.accumulate(eq) - 1),
            "AnnualizedVolPct": 100 * daily.std() * np.sqrt(252),
            "Trades": sum(t["Model"] == model for t in trades)})
    return history, pd.DataFrame(trades), pd.DataFrame(summary)


def setup_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"figure.facecolor": "#f4f7fc", "axes.facecolor": "white", "axes.spines.top": False,
        "axes.spines.right": False, "axes.labelcolor": "#334155", "text.color": "#0f172a", "font.size": 10,
        "axes.titleweight": "bold", "axes.grid": True, "grid.alpha": 0.16, "savefig.dpi": 140, "text.parse_math": False})
    return plt


def create_charts(predictions, metrics, equity, prices, cfg, folder):
    plt = setup_plots()
    folder.mkdir(exist_ok=True)
    colors = {"Hybrid": "#2563eb", "Shared": "#0d9488", "PriceOnly": "#d97706", "ToleranceMode": "#be185d", "LSTM": "#9333ea", "SPY buy/hold": "#64748b"}
    suffix = " | SYNTHETIC DEMO - NOT MARKET PERFORMANCE" if cfg.demo else ""
    latest_date = predictions.Date.max()
    fig, axes = plt.subplots(2, 2, figsize=(15, 10), layout="constrained")
    fig.suptitle(f"MONTHLY FORECAST DIAGNOSTICS | {cfg.horizon} sessions | {latest_date.date()}{suffix}", fontsize=15)
    ax = axes[0, 0]
    view = metrics.set_index("Model")
    order = [m for m in ["NoChange", "RecentMean", "PriceOnly", "Shared", "Hybrid", "ToleranceMode", "LSTM"] if m in view.index]
    vals = view.loc[order, "Within5Pct"]
    bars = ax.barh(order, vals, color=[colors.get(m, "#94a3b8") for m in order])
    ax.bar_label(bars, fmt="%.1f%%", padding=4)
    ax.axvline(90, color="#dc2626", ls="--", label="90% goal")
    ax.set(xlim=(0, 105), title="Actual price within forecast +/-5%", xlabel="Forward test hit rate (%)")
    ax.legend(loc="lower right", fontsize=8)
    ax = axes[0, 1]
    for model, g in equity.groupby("Model"):
        ax.plot(g.Date, g.Equity / cfg.initial_capital * 100, label=model, color=colors.get(model), lw=1.8)
    ax.set(title="Monthly rebalance: after costs", ylabel="Portfolio index (initial = 100)")
    ax.legend(fontsize=8)
    ax = axes[1, 0]
    for model, g in predictions.loc[predictions.Status == "Evaluated"].groupby("Model"):
        if model in ["Hybrid", "Shared", "NoChange"]:
            hits = g.groupby("Date").Within5.mean().astype(float).rolling(42, min_periods=21).mean() * 100
            ax.plot(hits.index, hits, label=model, color=colors.get(model, "#94a3b8"))
    ax.set(title="42-session rolling hit rate (overlapping outcomes)", ylim=(0, 100), ylabel="Within +/-5% (%)")
    ax.legend(fontsize=8)
    ax = axes[1, 1]
    latest = predictions.loc[(predictions.Date == latest_date) & (predictions.Model == "Hybrid")].sort_values("PredictedReturn")
    bars = ax.barh(latest.Ticker, latest.PredictedReturn * 100, color=np.where(latest.PredictedReturn >= 0, "#2563eb", "#e11d48"))
    ax.bar_label(bars, fmt="%.1f%%", padding=3, fontsize=8)
    ax.axvline(0, color="#64748b", lw=0.8)
    ax.margins(x=0.2)
    ax.set(title="Latest Hybrid forecasts | original unamplified returns", xlabel=f"Expected {cfg.horizon}-session return (%)")
    for ax in [axes[0, 1], axes[1, 0]]:
        ax.tick_params(axis="x", rotation=20)
    fig.savefig(folder / "dashboard.png")
    plt.close(fig)
    for ticker in cfg.tickers:
        stock = prices[ticker].tail(cfg.chart_sessions)
        start = stock.index.min()
        frame = predictions.loc[(predictions.Ticker == ticker) & predictions.Model.isin(colors)]
        fig, axes = plt.subplots(3, 1, figsize=(14, 11), gridspec_kw={"height_ratios": [2.1, 1.3, 1]}, layout="constrained")
        fig.suptitle(f"{ticker} | {cfg.horizon}-SESSION FORECAST REVIEW{suffix}", fontsize=16)
        axes[0].plot(stock.index, stock.Close, color="#0f172a", lw=2, label="Actual adjusted close")
        evaluated = frame.loc[(frame.Status == "Evaluated") & (frame.TargetDate >= start)]
        for model, g in evaluated.groupby("Model"):
            axes[0].plot(g.TargetDate, g.PredictedPrice, lw=1.25, alpha=0.85, label=f"{model} forecast (target date)", color=colors.get(model))
        current = frame.loc[(frame.Date == latest_date) & (frame.Model == "Hybrid")]
        if not current.empty:
            row = current.iloc[0]
            band = row.ResidualBand80 * 100
            text = f"LATEST SIGNAL  {latest_date.date()}\nCurrent adjusted close: ${row.Close:,.2f}\nForecast: ${row.PredictedPrice:,.2f} ({row.PredictedReturn:+.2%})\nGoal band: ${row.PredictedPrice * .95:,.2f} to ${row.PredictedPrice * 1.05:,.2f}\nHistorical 80% residual width: +/-{band:.1f}%\nFuture outcome: {row.Status}"
            axes[0].text(0.015, 0.98, text, transform=axes[0].transAxes, va="top", fontsize=9,
                bbox={"facecolor": "white", "edgecolor": "#cbd5e1", "alpha": .95, "boxstyle": "round,pad=.7"})
        axes[0].set(ylabel="Adjusted research price ($)", title="Forecasts are plotted on their outcome dates")
        axes[0].legend(loc="lower left", fontsize=8, ncol=2)
        hybrid = evaluated.loc[evaluated.Model == "Hybrid"].sort_values("TargetDate")
        if not hybrid.empty:
            axes[1].plot(hybrid.TargetDate, hybrid.ActualReturn * 100, color="#0f172a", label="Actual horizon return", lw=1.6)
            axes[1].plot(hybrid.TargetDate, hybrid.PredictedReturn * 100, color=colors["Hybrid"], label="Hybrid prediction", lw=1.6)
            err = (hybrid.ActualPrice / hybrid.PredictedPrice - 1) * 100
            axes[2].axhspan(-5, 5, color="#dcfce7", alpha=.9, label="Success: actual within forecast +/-5%")
            axes[2].plot(hybrid.TargetDate, err, color="#64748b", lw=1)
            missed = err.abs() > 5
            axes[2].scatter(hybrid.loc[missed, "TargetDate"], err[missed], s=16, color="#e11d48", label="Outside target band", zorder=3)
        for ax in axes[1:]:
            ax.axhline(0, color="#94a3b8", lw=.8)
            ax.legend(fontsize=8, loc="upper left")
        axes[1].set(ylabel="Return (%)", title="Magnitude and direction: original prediction values")
        axes[2].set(ylabel="Actual / forecast - 1 (%)", title="Price tolerance diagnostic")
        for ax in axes:
            ax.set_xlim(stock.index.min(), stock.index.max())
            ax.tick_params(axis="x", rotation=20)
        fig.savefig(folder / f"{ticker.replace('^', 'index_')}_monthly.png")
        plt.close(fig)


def write_report(predictions, metrics, grouped, selective, portfolio, weights, cfg, root):
    latest_date = predictions.Date.max()
    latest = predictions.loc[(predictions.Date == latest_date) & (predictions.Model == "Hybrid")].copy()
    latest["ForecastReturnPct"] = latest.PredictedReturn * 100
    latest["BandLow"] = latest.PredictedPrice * (1 - cfg.tolerance)
    latest["BandHigh"] = latest.PredictedPrice * (1 + cfg.tolerance)
    latest["HistoricalHitPct"] = latest.ValidationWithin5 * 100
    latest = latest.sort_values("ForecastReturnPct", ascending=False)
    latest.to_csv(root / "data" / "latest_forecasts.csv", index=False, encoding="utf-8-sig")
    def table(frame):
        return frame.to_html(index=False, border=0, float_format=lambda x: f"{x:,.2f}", na_rep="—", escape=True)
    cards = []
    for name in ["Hybrid", "Shared", "PriceOnly", "NoChange"]:
        row = metrics.loc[metrics.Model == name].iloc[0]
        cards.append(f'<div class="card"><span>{name}</span><strong>{row.Within5Pct:.1f}%</strong><small>±5% 이내 · {int(row.Samples):,}건<br>비중첩 {row.NonOverlapWithin5Pct:.1f}% / {int(row.NonOverlapDateCount)}개 평가일</small></div>')
    demo = '<div class="warning">합성 데이터로 만든 실행 예제입니다. 아래 수치와 차트는 실제 주식 성과가 아닙니다.</div>' if cfg.demo else ''
    quality = pd.read_csv(root / "data" / "data_quality.csv")
    coverage = pd.read_csv(root / "data" / "prediction_coverage.csv")
    comparison = pd.read_csv(root / "data" / "baseline_comparison.csv")
    image_cards = ''.join(f'<details><summary>{escape(t)} — 월간 가격·수익률·오차</summary><img loading="lazy" src="charts/{escape(t)}_monthly.png"></details>' for t in cfg.tickers)
    missing = sorted(set(cfg.tickers) - set(latest.Ticker))
    html = f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>월간 주가 예측 진단</title><style>
body{{margin:0;background:#f3f6fb;color:#17243b;font-family:Segoe UI,Malgun Gothic,sans-serif;line-height:1.65}}main{{max-width:1240px;margin:auto;padding:36px 24px}}h1{{font-size:34px;margin-bottom:4px}}h2{{margin-top:38px}}.muted,small{{color:#64748b}}.cards{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px;margin:26px 0}}.card,section,details{{background:white;border:1px solid #dfe7f2;border-radius:14px;padding:20px;margin-bottom:14px}}.card strong{{display:block;font-size:36px;color:#2563eb}}.card small{{display:block}}img{{width:100%;border-radius:12px}}.scroll{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-size:13px;white-space:nowrap}}th,td{{padding:10px 12px;text-align:right;border-bottom:1px solid #e2e8f0}}th{{background:#eff4fc}}td:first-child,th:first-child{{text-align:left}}.warning{{background:#fff2cf;padding:18px;border-radius:12px}}summary{{cursor:pointer;font-weight:600}}code{{background:#eef2f7;padding:2px 6px}}@media(max-width:800px){{.cards{{grid-template-columns:repeat(2,1fr)}}main{{padding:20px 12px}}}}</style>
<main><p class="muted">미국 주식 · 미사용 미래 구간 검증 · 공통 모델 + 종목별 모델</p><h1>한 달 뒤, 얼마나 가까이 맞혔나?</h1>
<p>데이터 품질 검사 후 공통 신호 기준일 <b>{latest_date.date()}</b> · 예측 기간 <b>{cfg.horizon}거래일</b> · 성공 기준 <b>실제 가격 ∈ 예측 가격 × [0.95, 1.05]</b></p>{demo}
<div class="cards">{''.join(cards)}</div><img src="charts/dashboard.png" alt="모델 성적, 모의투자 성과, 최근 적중률, 최신 예측">
<section><h2>데이터 오염과 누락 검사</h2><p>잘못된 OHLCV·충돌 중복은 격리하고, 급등락·거래량 급증은 자동 삭제하지 않고 검토 대상으로 남깁니다. 격리/검토 기록 {len(quality):,}건. 구조 검사는 정상처럼 보이는 잘못된 가격까지 검출하지 못하므로 의심 구간은 별도 공급자·공시와 대조해야 합니다.</p><div class="scroll">{table(coverage)}</div><details><summary>오염·급변 기록 보기 (최대 50건)</summary><div class="scroll">{table(quality.head(50))}</div></details></section>
<section><h2>최신 예측 — 정답이 나오기 전에는 평가 대기</h2><p>가격은 분할을 반영한 Yahoo 종가 기준이며 배당 재투자를 포함하지 않습니다. 실제 주문용 원시 호가와 다릅니다. 가격대를 넓혀 적중률을 올리지 않으며 목표 폭은 항상 ±5%입니다.</p>
<div class="scroll">{table(latest[['Ticker','Close','PredictedPrice','ForecastReturnPct','BandLow','BandHigh','HistoricalHitPct','Status']])}</div><p>최신 예측 누락 종목: {escape(', '.join(missing) or '없음')}</p></section>
<section><h2>모델이 단순 예측보다 나은가?</h2><p>Within5Pct가 핵심 성적입니다. NoChange는 현재 가격 그대로, RecentMean은 최근 63일 평균 수익률을 사용합니다. PriceOnly는 주가·거래량, Shared는 시장지표까지, Hybrid는 과거 검증에서 선택한 종목별 혼합입니다.</p>
<div class="scroll">{table(metrics)}</div><p>ToleranceMode는 비슷한 과거 사례에서 ±5% 폭에 가장 많은 정답이 들어오는 중심 가격을 찾습니다. 후보 이웃 수는 내부 검증에서만 선택합니다. RadiusFor90Pct는 현재 오차 분포에서 90%를 포함하려면 필요한 반경을 사후 진단한 값이며, 성공 기준 ±5%를 바꾸지 않습니다.</p><p>Hit95Low/High는 날짜별 평균 적중률에 대한 {cfg.horizon}일 블록 부트스트랩의 대략적인 95% 구간입니다. 짧은 기간·국면 변화·여러 실험의 영향을 완전히 해결하지 않습니다. 비중첩 표본도 종목 간에는 상관되어 있습니다.</p></section>
<section><h2>기준선보다 좋아진 차이도 불확실성을 확인</h2><p>같은 날짜·같은 종목의 성공 여부 차이를 비교합니다. HitImprovement_pp가 양수여도 Paired95Low_pp가 0 이하라면 이번 표본에서 개선이 안정적이라고 단정하기 어렵습니다. 여러 모델을 비교한 선택 효과까지 보정한 검정은 아닙니다.</p><div class="scroll">{table(comparison)}</div></section>
<section><h2>과거 성적이 좋았던 예측만 선택하면?</h2><p>평가 시점 이전 검증 적중률로 선택했습니다. HistoricalThresholdPct는 미래 확률이 아닙니다. FutureWithin5Pct와 CoveragePct를 함께 보세요. 매일 생성한 월간 정답은 서로 겹치므로 건수를 독립 시행 횟수로 해석하면 안 됩니다.</p><div class="scroll">{table(selective)}</div></section>
<section><h2>어떤 종목·연도·시장 상황에서 실패하나?</h2><div class="scroll">{table(grouped.loc[grouped.Model == 'Hybrid'])}</div></section>
<section><h2>공통 패턴과 종목 고유 패턴</h2><p>개별 모델이 이전 검증 구간에서 개선을 보인 경우에만 LocalWeight를 높입니다. 0은 공통 모델, 1은 개별 모델입니다. 검증 표본이 부족하면 공통 모델을 사용합니다. 실적 발표, 제품 일정, 수주 등 종목 이벤트는 현재 입력에 없으며, 추가할 때도 당시 공개 시점의 이력 데이터가 필요합니다.</p><div class="scroll">{table(weights.loc[weights.FoldStart == weights.FoldStart.max()])}</div></section>
<section><h2>비용을 반영한 월간 모의투자</h2><p>종가 확정 후 신호 → 다음 거래일 시가 체결, {cfg.horizon}거래일마다 리밸런싱, 상위 {cfg.top_k}종목, 진입 기준 {cfg.buy_threshold:.1%}. 편도 수수료 {cfg.fee_bps}bp + 슬리피지 {cfg.slippage_bps}bp. 수정가격의 소수 단위로 계산하는 연구용 포트폴리오이며 실제 주식 수량·배당금·세금·환율·호가 제약은 반영하지 않습니다.</p><div class="scroll">{table(portfolio)}</div></section>
<h2>종목별 그래프</h2>{image_cards}
<section><h2>결과를 읽는 순서</h2><ol><li>Hybrid의 ±5% 적중률을 NoChange와 비교합니다.</li><li>Shared와 PriceOnly를 비교해 시장 정보가 도움이 되는지 봅니다.</li><li>Hybrid와 Shared를 비교해 종목별 학습의 추가 효과를 봅니다.</li><li>종목·국면·비중첩 평가에서 개선이 반복되는지 확인합니다.</li><li>아직 보지 않은 다음 기간에 같은 설정을 고정해 검증합니다.</li></ol><p>반복 확인한 기간은 이후 모델 선택에 사용된 검증 기간으로 취급해야 합니다. 90%를 달성했다고 자동 주장하지 않으며 미래 성능을 보장하지 않습니다.</p></section>
</main></html>'''
    (root / "report.html").write_text(html, encoding="utf-8")


def run(cfg):
    root = Path(cfg.output)
    data = root / "data"
    data.mkdir(parents=True, exist_ok=True)
    prices = load_prices(cfg)
    # Retain quarantine evidence; do not value portfolios at invented closing prices.
    last_valid = {}
    for ticker in dict.fromkeys([*cfg.tickers, *CONTEXT]):
        complete = prices[ticker].dropna(subset=["Open", "High", "Low", "Close"])
        if complete.empty:
            raise ValueError(f"No structurally valid prices for {ticker}")
        last_valid[ticker] = complete.index.max()
    common_asof = min(last_valid.values())
    raw_last = max(frame.index.max() for frame in prices.values())
    if common_asof < raw_last:
        LOG.warning("Latest common valid session is %s; later incomplete/quarantined bars through %s excluded and logged in data_quality.csv", common_asof.date(), raw_last.date())
    prices = {ticker: frame.loc[:common_asof].copy() for ticker, frame in prices.items()}
    panel, calendar, price_cols, full_cols = build_panel(prices, cfg)
    latest = calendar.max()
    if (pd.Timestamp(datetime.now(ZoneInfo("Asia/Seoul")).date()) - latest).days > 5 and not cfg.demo:
        LOG.warning("Latest available completed US session is %s; data may be stale", latest.date())
    panel.to_csv(data / "features_and_targets.csv", index=False, encoding="utf-8-sig")
    pred, audit, weights = walk_forward(panel, calendar, price_cols, full_cols, cfg)
    metrics, grouped, ranks, selective = evaluate(pred, cfg)
    comparison = compare_baseline(pred, cfg)
    evaluated_dates = calendar[-cfg.backtest_sessions:]
    expected_matured = sum(calendar.get_indexer(evaluated_dates) + cfg.horizon < len(calendar))
    coverage = []
    for (model, ticker), g in pred.groupby(["Model", "Ticker"]):
        coverage.append({"Model": model, "Ticker": ticker, "ExpectedSignals": len(evaluated_dates),
            "PredictedSignals": len(g), "MissingSignals": len(evaluated_dates) - len(g),
            "ExpectedMatured": expected_matured, "Evaluated": int((g.Status == "Evaluated").sum()),
            "MissingOutcomes": int((g.Status == "MissingOutcome").sum()), "Pending": int((g.Status == "Pending").sum())})
    present = {(x["Model"], x["Ticker"]) for x in coverage}
    for model in pred.Model.unique():
        for ticker in cfg.tickers:
            if (model, ticker) not in present:
                coverage.append({"Model": model, "Ticker": ticker, "ExpectedSignals": len(evaluated_dates), "PredictedSignals": 0,
                    "MissingSignals": len(evaluated_dates), "ExpectedMatured": expected_matured, "Evaluated": 0,
                    "MissingOutcomes": 0, "Pending": 0})
    coverage = pd.DataFrame(coverage)
    try:
        equity, trades, portfolio = simulate(pred, prices, calendar, cfg)
        (data / "portfolio_status.txt").write_text("OK: monthly research simulation completed", encoding="utf-8")
    except ValueError as exc:
        LOG.error("Portfolio unavailable: %s", exc)
        equity = pd.DataFrame(columns=["Model", "Date", "Equity", "Cash", "Holdings"])
        trades = pd.DataFrame(columns=["Model", "Date", "Ticker", "Side"])
        portfolio = pd.DataFrame([{"Status": "Unavailable: missing execution/valuation data", "Reason": str(exc)}])
        (data / "portfolio_status.txt").write_text(str(exc), encoding="utf-8")
    for name, frame in {"predictions": pred, "metrics": metrics, "diagnostics_by_group": grouped,
        "rank_diagnostics": ranks, "selective_evaluation": selective, "training_audit": audit,
        "stock_model_weights": weights, "portfolio_daily": equity, "trades": trades,
        "portfolio_summary": portfolio, "prediction_coverage": coverage, "baseline_comparison": comparison}.items():
        frame.to_csv(data / f"{name}.csv", index=False, encoding="utf-8-sig")
    metadata = {"config": asdict(cfg), "as_of": str(latest.date()), "source_latest_date": str(raw_last.date()),
        "per_ticker_last_valid": {t: str(d.date()) for t, d in last_valid.items()}, "synthetic": cfg.demo,
        "price_basis": "Yahoo historical Open/Close, split-adjusted, no dividend reinvestment", "feature_columns": full_cols,
        "macro_policy": "release-event CSV only" if cfg.macro_csv else "No FRED period-date merge; daily market proxies only",
        "selection_policy": "chronological inner validation; forward test never used for fold model selection"}
    (root / "run_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    create_charts(pred, metrics, equity, prices, cfg, root / "charts")
    write_report(pred, metrics, grouped, selective, portfolio, weights, cfg, root)
    LOG.info("Completed report: %s", (root / "report.html").resolve())
    print(metrics[["Model", "Within5Pct", "NonOverlapWithin5Pct", "ReturnMAE_pp"]].to_string(index=False))
    return pred, metrics


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tickers", default=DEFAULT_TICKERS)
    parser.add_argument("--start", default="2019-01-01")
    parser.add_argument("--horizon", type=int, default=21, help="Trading sessions, approximately one month")
    parser.add_argument("--backtest-sessions", type=int, default=252)
    parser.add_argument("--retrain-every", type=int, default=21)
    parser.add_argument("--train-sessions", type=int, default=1008)
    parser.add_argument("--validation-sessions", type=int, default=84)
    parser.add_argument("--min-train", type=int, default=252)
    parser.add_argument("--fee-bps", type=float, default=5)
    parser.add_argument("--slippage-bps", type=float, default=5)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--buy-threshold", type=float, default=0.02)
    parser.add_argument("--chart-sessions", type=int, default=120)
    parser.add_argument("--lstm", action="store_true", help="Add optional TensorFlow LSTM comparison")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--demo", action="store_true", help="Synthetic test data, never actual market performance")
    parser.add_argument("--offline", action="store_true", help="Use explicitly cached adjusted prices")
    parser.add_argument("--macro-csv", help="Optional point-in-time release-event CSV")
    parser.add_argument("--output")
    args = vars(parser.parse_args())
    args["tickers"] = tuple(dict.fromkeys(t.strip().upper() for t in args["tickers"].split(",") if t.strip()))
    args["output"] = args["output"] or ("output_demo" if args["demo"] else "output")
    cfg = Config(**args)
    for key in ["horizon", "backtest_sessions", "retrain_every", "train_sessions", "validation_sessions", "min_train", "top_k", "chart_sessions", "epochs"]:
        if getattr(cfg, key) <= 0:
            parser.error(f"{key} must be positive")
    if cfg.backtest_sessions <= cfg.horizon:
        parser.error("backtest-sessions must exceed horizon")
    if not cfg.tickers or cfg.fee_bps < 0 or cfg.slippage_bps < 0:
        parser.error("Specify tickers and nonnegative trading costs")
    return cfg


if __name__ == "__main__":
    import sys
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if "--legacy" in sys.argv:
        sys.argv.remove("--legacy")
        try:
            run(parse_args())
        except Exception:
            LOG.exception("Run failed. No successful performance claim was produced.")
            raise SystemExit(1)
    else:
        import range_US  # imported here: range_US builds on this module
        try:
            range_US.run(range_US.parse_args())
        except Exception:
            LOG.exception("Forecast run failed. No report was produced.")
            raise SystemExit(1)
