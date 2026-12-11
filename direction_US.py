"""AI up/down forecasts for 1, 3, 6, 9 and 12 months with three models (2 ML + 1 deep learning), checked honestly.

Process (also shown on the page):
  1. Features known at each day's close: the stock's returns, trend, volatility, RSI,
     MACD and volume, plus market context (S&P 500, Nasdaq, bonds, dollar, VIX).
  2. Three models learn "was the price higher N months later?" from the last four years:
       GradientBoost - machine learning: trees that correct each other's mistakes
       RandomForest  - machine learning: averages many independent decision trees
       DenseLSTM     - deep learning, the original project's model: an LSTM reads the stock's
                       last 10 sessions in order, Dense layers turn that into a chance
     Ensemble is the average of the three probabilities. A call is "up" at 50% or more.
  3. Walk-forward test from 2012: the models are retrained every three months and only
     learn from outcomes already known on the day they predict. Nothing from the future.
  4. The check reports accuracy, the "always up" result on the same days (so nobody
     mistakes a rising market for skill), whether "70% up" really rose about 70% of the
     time, and a year-by-year table. Live calls are appended to
     data/direction_live_log.csv and never rewritten.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier

import daily_US as base

DIR_HORIZONS = {"1M": 21, "3M": 63, "6M": 126, "9M": 189, "12M": 252}
DIR_HORIZON_KO = {"1M": "1달", "3M": "3달", "6M": "6달", "9M": "9달", "12M": "1년"}
ML_NAMES = ["GradientBoost", "RandomForest"]
MODEL_NAMES = ML_NAMES + ["DenseLSTM"]
MODEL_KO = {"GradientBoost": "그래디언트 부스팅", "RandomForest": "랜덤 포레스트", "DenseLSTM": "Dense-LSTM(딥러닝)", "Ensemble": "3개 평균"}
DIR_VERSION = "direction-v2"  # v1 (until 2026-12-10): Logistic + GradientBoost + RandomForest
DIR_KEY = ["ForecastDate", "Ticker", "Horizon", "Model"]
TRAIN_SESSIONS = 1008
RETRAIN_EVERY = 63
BACKTEST_START = "2012-01-01"
REFRESH_DAYS = 28
PROB_BANDS = [0, .4, .5, .6, .7, .8, .9, 1]
SEQ_LEN = 10  # sessions the LSTM reads, as in the original Dense-LSTM


def make_model(name):
    if name == "GradientBoost":
        return HistGradientBoostingClassifier(max_iter=150, max_leaf_nodes=7, min_samples_leaf=50,
            l2_regularization=10, learning_rate=0.05, random_state=42)
    return RandomForestClassifier(n_estimators=150, max_depth=6, min_samples_leaf=50, max_features=0.5,
        n_jobs=-1, random_state=42)


def seq_features(cols):
    """Signals that change day by day (the stock-identity columns are left to the tree models)."""
    return [c for c in cols if not c.startswith("stock_")]


def lag_name(col, k):
    return f"{col}@{k}"  # the signal k sessions earlier


def add_sequences(usable, cols):
    """Give every row the same stock's previous SEQ_LEN-1 rows of signals, for the LSTM.

    Only rows on or before the row's own date are used, so nothing comes from the future.
    Today's values stay in the original columns (k = 0); a stock's first rows repeat its earliest values.
    """
    sc = seq_features(cols)
    usable = usable.sort_values(["Ticker", "Date"])
    g = usable.groupby("Ticker", sort=False)[sc]
    first = g.transform("first")
    blocks = [g.shift(k).fillna(first).astype(np.float32).set_axis([lag_name(c, k) for c in sc], axis=1)
              for k in range(1, SEQ_LEN)]
    return pd.concat([usable, *blocks], axis=1)


def seq_tensor(frame, cols):
    """(rows, SEQ_LEN, signals), oldest session first."""
    sc = seq_features(cols)
    steps = [[c if k == 0 else lag_name(c, k) for c in sc] for k in reversed(range(SEQ_LEN))]
    return np.stack([frame[s].to_numpy(np.float32) for s in steps], axis=1)


class OnColumns:
    """A scikit-learn model that reads only today's columns, so every model takes the same frame."""
    def __init__(self, model, cols):
        self.model, self.cols = model, cols

    def fit(self, frame, y):
        self.model.fit(frame[self.cols], y)
        return self

    def predict_proba(self, frame):
        return self.model.predict_proba(frame[self.cols])


class DenseLSTM:
    """The original project's deep-learning model, turned into an up/down classifier.

    LSTM(64) -> BatchNormalization -> Dense(32, relu) -> Dropout(0.5) -> Dense(1, sigmoid).
    Inputs are standardised with the training rows only. The last tenth of the training dates
    (all with known outcomes) decide when to stop training. Fixed seeds and deterministic ops
    make a refit on the same data give the same chances.
    """
    EPOCHS, BATCH, PATIENCE = 20, 256, 3

    def __init__(self, cols):
        self.cols = cols

    def _x(self, frame):
        return np.clip((seq_tensor(frame, self.cols) - self.mu) / self.sd, -6, 6)

    def fit(self, frame, y):
        import tensorflow as tf
        tf.keras.utils.set_random_seed(42)
        tf.config.experimental.enable_op_determinism()
        raw = seq_tensor(frame, self.cols)
        flat = raw.reshape(-1, raw.shape[2])
        self.mu, self.sd = flat.mean(0), flat.std(0) + 1e-6
        X, y = self._x(frame), np.asarray(y, dtype=np.float32)
        dates = np.sort(frame.Date.unique())
        late = frame.Date.to_numpy() >= dates[int(len(dates) * .9)]
        m = tf.keras.Sequential([tf.keras.layers.Input(shape=X.shape[1:]),
            tf.keras.layers.LSTM(64, activation="tanh"), tf.keras.layers.BatchNormalization(),
            tf.keras.layers.Dense(32, activation="relu"), tf.keras.layers.Dropout(0.5),
            tf.keras.layers.Dense(1, activation="sigmoid")])
        m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3, clipvalue=1.0), loss="binary_crossentropy")
        m.fit(X[~late], y[~late], validation_data=(X[late], y[late]), epochs=self.EPOCHS, batch_size=self.BATCH,
              verbose=0, callbacks=[tf.keras.callbacks.EarlyStopping(patience=self.PATIENCE, restore_best_weights=True)])
        self.model = m
        return self

    def predict_proba(self, frame):
        p = self.model.predict(self._x(frame), batch_size=4096, verbose=0).ravel().astype(float)
        return np.column_stack([1 - p, p])


def horizon_panel(prices, tickers, h):
    cfg = base.Config(tickers=tuple(tickers), horizon=h)
    panel, calendar, _, full_cols = base.build_panel(prices, cfg)
    usable = panel.loc[np.isfinite(panel[full_cols]).all(axis=1)].copy()
    usable["Up"] = (usable.ActualReturn > 0).astype(float)
    return add_sequences(usable, full_cols), calendar, full_cols


def known_training(usable, calendar, day):
    """Rows from the last four years whose N-month outcome was known before `day`."""
    i = calendar.get_loc(day)
    start = calendar[max(0, i - TRAIN_SESSIONS)]
    return usable.loc[(usable.Date >= start) & (usable.Date < day) & (usable.TargetDate < day) & usable.ActualReturn.notna()]


def fit_models(train, cols):
    y = train.Up.astype(int).to_numpy()
    models = {name: OnColumns(make_model(name), cols).fit(train, y) for name in ML_NAMES}
    models["DenseLSTM"] = DenseLSTM(cols).fit(train, y)
    return models


def predict_block(train, test, cols, models=None):
    models = models or fit_models(train, cols)
    out = {name: m.predict_proba(test)[:, 1] for name, m in models.items()}
    out["Ensemble"] = np.mean([out[n] for n in MODEL_NAMES], axis=0)
    return out


REASON_TOP = 5


def explain(models, train, test, cols, top=REASON_TOP):
    """Why the ensemble said what it said, per stock.

    For one signal at a time, the value is swapped for a typical one (the training median;
    for the stock's own identity, "no particular stock") and the ensemble is asked again.
    Delta = chance with the real value - chance with the typical value, so +0.04 means the
    signal pushed the chance up by 4 percentage points.
    Market signals (S&P 500, Nasdaq, bonds, dollar, VIX) are the same for every stock, so they
    are swapped together and kept as one "market" row (Rank 0); the top-5 come from the
    stock's own signals. Signals that move together share the credit: a guide, not a proof.
    For the LSTM only today's value is swapped; the earlier sessions it reads stay as they were.
    """
    X = test.reset_index(drop=True)
    base = np.mean([m.predict_proba(X)[:, 1] for m in models.values()], axis=0)
    med = train[cols].median()
    groups = {c: [c] for c in cols if not c.startswith(("stock_", "ctx_"))}
    stock_cols = [c for c in cols if c.startswith("stock_")]
    market_cols = [c for c in cols if c.startswith("ctx_")]
    if stock_cols:
        groups["stock"] = stock_cols
    if market_cols:
        groups["market"] = market_cols
    rows = []
    for g, members in groups.items():
        Z = X.copy()
        for c in members:
            Z[c] = 0.0 if g == "stock" else med[c]
        delta = base - np.mean([m.predict_proba(Z)[:, 1] for m in models.values()], axis=0)
        single = g in X.columns
        for i, t in enumerate(test.Ticker.to_numpy()):
            rows.append({"Ticker": t, "Feature": g, "Value": X.at[i, g] if single else np.nan,
                         "Typical": med[g] if single else np.nan, "Delta": delta[i], "ProbUp": base[i]})
    r = pd.DataFrame(rows)
    own = r.loc[r.Feature != "market"].assign(Abs=lambda f: f.Delta.abs()).sort_values(["Ticker", "Abs"], ascending=[True, False])
    own["Rank"] = own.groupby("Ticker").cumcount() + 1
    market = r.loc[r.Feature == "market"].assign(Rank=0)
    out = pd.concat([market, own.loc[own.Rank <= top].drop(columns="Abs")])
    return out.sort_values(["Ticker", "Rank"]).reset_index(drop=True)


def long_format(test, probs, horizon):
    frames = []
    for name, p in probs.items():
        f = test[["Date", "Ticker", "Close", "ActualReturn", "TargetDate"]].copy()
        f["Horizon"], f["Model"], f["ProbUp"] = horizon, name, p
        frames.append(f)
    return pd.concat(frames, ignore_index=True)


def direction_backtest(prices, tickers, start=BACKTEST_START, retrain=RETRAIN_EVERY, horizons=DIR_HORIZONS):
    rows = []
    for name, h in horizons.items():
        usable, calendar, cols = horizon_panel(prices, tickers, h)
        eval_dates = calendar[calendar >= pd.Timestamp(start)]
        for b in range(0, len(eval_dates), retrain):
            dates = eval_dates[b:b + retrain]
            train = known_training(usable, calendar, dates[0])
            test = usable.loc[usable.Date.isin(dates) & usable.ActualReturn.notna()]
            if test.empty or train.Date.nunique() < 252 or train.Up.nunique() < 2:
                continue
            rows.append(long_format(test, predict_block(train, test, cols), name))
    r = pd.concat(rows, ignore_index=True)
    r["Call"] = np.where(r.ProbUp >= .5, "Up", "Down")
    r["Correct"] = (r.ProbUp >= .5) == (r.ActualReturn > 0)
    return r


def direction_latest(prices, tickers, horizons=DIR_HORIZONS, reasons=None):
    """Today's chances. Pass a list as `reasons` to also collect the top-5 reasons per stock and horizon."""
    rows = []
    for name, h in horizons.items():
        usable, calendar, cols = horizon_panel(prices, tickers, h)
        day = calendar.max()
        train = usable.loc[(usable.Date >= calendar[max(0, len(calendar) - 1 - TRAIN_SESSIONS)])
            & (usable.TargetDate <= day) & usable.ActualReturn.notna()]
        test = usable.loc[usable.Date == day]
        if test.empty or train.Up.nunique() < 2:
            continue
        models = fit_models(train, cols)
        rows.append(long_format(test, predict_block(train, test, cols, models), name))
        if reasons is not None:
            why = explain(models, train, test, cols)
            why.insert(0, "Horizon", name)
            why.insert(0, "Date", day.strftime("%Y-%m-%d"))
            reasons.append(why)
    r = pd.concat(rows, ignore_index=True)
    r["Call"] = np.where(r.ProbUp >= .5, "Up", "Down")
    return r


def scorecard(bt):
    rows = []
    for (h, m), g in bt.groupby(["Horizon", "Model"], sort=False):
        up = g.ActualReturn > 0
        calls_up = g.ProbUp >= .5
        rows.append({"Horizon": h, "Model": m, "N": len(g), "AccuracyPct": 100 * g.Correct.mean(),
            "AlwaysUpPct": 100 * up.mean(), "UpCallSharePct": 100 * calls_up.mean(),
            "UpCallRightPct": 100 * up[calls_up].mean() if calls_up.any() else np.nan,
            "DownCallRightPct": 100 * (~up[~calls_up]).mean() if (~calls_up).any() else np.nan,
            "AvgProbUpPct": 100 * g.ProbUp.mean(), "Period": f"{g.Date.min():%Y-%m}~{g.Date.max():%Y-%m}"})
    return pd.DataFrame(rows)


def calibration(bt, model="Ensemble"):
    g = bt.loc[bt.Model == model].copy()
    g["Band"] = pd.cut(g.ProbUp, PROB_BANDS, include_lowest=True)
    c = g.groupby(["Horizon", "Band"], observed=True, sort=False).agg(N=("ProbUp", "size"),
        SaidPct=("ProbUp", lambda x: 100 * x.mean()), RosePct=("ActualReturn", lambda x: 100 * (x > 0).mean())).reset_index()
    c["Order"] = c.Horizon.map(list(DIR_HORIZONS).index)
    c = c.sort_values(["Order", "Band"]).drop(columns="Order")
    c["Band"] = c.Band.map(lambda b: f"{max(0, b.left) * 100:.0f}~{b.right * 100:.0f}%")
    return c.loc[c.N >= 100].reset_index(drop=True)


def by_year(bt, model="Ensemble"):
    g = bt.loc[bt.Model == model].copy()
    g["Year"] = g.Date.dt.year
    t = g.groupby(["Horizon", "Year"], sort=False).agg(AccuracyPct=("Correct", lambda x: 100 * x.mean()),
        AlwaysUpPct=("ActualReturn", lambda x: 100 * (x > 0).mean())).reset_index()
    t["Order"] = t.Horizon.map(list(DIR_HORIZONS).index)
    return t.sort_values(["Order", "Year"]).drop(columns="Order").reset_index(drop=True)


SUMMARY_FILES = {"card": "direction_scorecard.csv", "cal": "direction_calibration.csv", "years": "direction_by_year.csv"}


def summarize(bt):
    return {"card": scorecard(bt), "cal": calibration(bt), "years": by_year(bt)}


def load_or_refresh_summary(prices, tickers, data_dir, force=False):
    """The full walk-forward is heavy (~30 min, ~150 MB of rows), so only its summary tables are kept.
    They are recomputed when missing, built by another version or ticker list, or four weeks old."""
    meta_path = data_dir / "direction_backtest_meta.json"
    paths = {k: data_dir / f for k, f in SUMMARY_FILES.items()}
    if not force and meta_path.exists() and all(x.exists() for x in paths.values()):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(meta["computed_at"])).days
        if meta.get("version") == DIR_VERSION and meta.get("tickers") == list(tickers) and age < REFRESH_DAYS:
            return {k: pd.read_csv(x) for k, x in paths.items()}
    bt = direction_backtest(prices, tickers)
    out = summarize(bt)
    for k, x in paths.items():
        out[k].to_csv(x, index=False, encoding="utf-8-sig")
    meta_path.write_text(json.dumps({"version": DIR_VERSION, "tickers": list(tickers),
        "computed_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "through": str(bt.Date.max().date()), "rows": int(len(bt))}, indent=2), encoding="utf-8")
    return out


def live_log_rows(latest, recorded_at):
    f = latest[["Date", "Ticker", "Horizon", "Model", "ProbUp", "Call", "Close"]].copy()
    f["ForecastDate"] = f.pop("Date").dt.strftime("%Y-%m-%d")
    f["H"] = f.Horizon.map(DIR_HORIZONS)
    f["RecordedAtUTC"], f["ModelVersion"] = recorded_at, DIR_VERSION
    return f


def score_live(log, prices, calendar):
    log = log.copy()
    rose = []
    for r in log.itertuples():
        d = pd.Timestamp(r.ForecastDate)
        if d not in calendar or r.Ticker not in prices or calendar.get_loc(d) + int(r.H) >= len(calendar):
            rose.append(np.nan)
            continue
        later = float(prices[r.Ticker].Close.reindex(calendar).iloc[calendar.get_loc(d) + int(r.H)])
        rose.append(float(later > r.Close))
    log["Rose"] = rose
    log["Correct"] = np.where(np.isnan(log.Rose), np.nan, (log.Call == "Up") == (log.Rose == 1))
    return log


def run_direction(prices, tickers, data_dir, live=True, recorded_at=None, force_backtest=False):
    import prob_US  # append-only helper shared with the probability log
    summary = load_or_refresh_summary(prices, tickers, data_dir, force_backtest)
    card, cal, years = summary["card"], summary["cal"], summary["years"]
    why = []
    latest = direction_latest(prices, tickers, reasons=why)
    latest.to_csv(data_dir / "direction_latest.csv", index=False, encoding="utf-8-sig")
    if why:
        pd.concat(why, ignore_index=True).to_csv(data_dir / "direction_reasons.csv", index=False, encoding="utf-8-sig")
    scored = pd.DataFrame(columns=DIR_KEY + ["ProbUp", "Call", "Rose", "Correct"])
    if live:
        log = prob_US.append_only(data_dir / "direction_live_log.csv", live_log_rows(latest, recorded_at), DIR_KEY)
        scored = score_live(log, prices, prices["SPY"].index)
        scored.to_csv(data_dir / "direction_live_scored.csv", index=False, encoding="utf-8-sig")
    return {"latest": latest, "card": card, "cal": cal, "years": years, "live": scored}


def honest_verdict(card, cal):
    """Plain-language verdict computed from the numbers, so the page cannot sound better than the record."""
    e = card.loc[card.Model == "Ensemble"].set_index("Horizon")
    beat = [h for h in DIR_HORIZONS if h in e.index and e.loc[h, "AccuracyPct"] > e.loc[h, "AlwaysUpPct"]]
    if beat:
        head = "AI(3개 평균)가 '무조건 오른다'보다 나았던 기간: " + ", ".join(DIR_HORIZON_KO[h] for h in beat) + "."
    else:
        head = "<b>모든 기간에서 AI(3개 평균)의 적중률은 '무조건 오른다'고 말한 것보다 낮았습니다.</b>"
    lines, gaps = [], []
    for h in DIR_HORIZONS:
        g = cal.loc[(cal.Horizon == h) & (cal.N >= 1000)]
        if len(g) >= 2:
            lo, hi = g.iloc[0], g.iloc[-1]
            gaps.append(hi.RosePct - lo.RosePct)
            lines.append(f"{DIR_HORIZON_KO[h]}: AI가 {lo.Band}라고 했을 때 실제 {lo.RosePct:.0f}% 올랐고, {hi.Band}라고 했을 때 {hi.RosePct:.0f}% 올랐습니다.")
    if gaps and max(gaps) < 10:
        spread = ("AI가 말하는 확률이 높든 낮든 실제로 오른 비율은 큰 차이가 없었습니다. "
                  "즉 지금의 AI는 <b>어떤 종목이 더 오를지 구별하지 못합니다</b>. 아래 예측은 기록·검증용이며 투자 판단 근거로 쓰면 안 됩니다.")
    else:
        spread = "AI가 높은 확률을 말할수록 실제로 더 오른 기간이 있습니다. 그래도 아래 표의 실제 비율을 함께 보고 판단하세요."
    return (f'<div class="note" style="border-left:4px solid #c0392b;padding:.6em 1em;background:#fdf2f0;margin:1em 0">'
            f'<p>{head} {spread}</p>'
            f'<ul>{"".join(f"<li>{x}</li>" for x in lines)}</ul></div>')


def direction_section(d, table):
    latest, card, cal, years, live = d["latest"], d["card"], d["cal"], d["years"], d["live"]
    if latest.empty:
        return ""
    hs = [h for h in DIR_HORIZONS if h in set(latest.Horizon)]
    ens = latest.loc[latest.Model == "Ensemble"].pivot(index="Ticker", columns="Horizon", values="ProbUp")[hs]
    today = pd.DataFrame({"종목": ens.index})
    for h in hs:
        today[DIR_HORIZON_KO[h]] = [("▲ 오름 " if p >= .5 else "▼ 내림 ") + f"{100 * p:.0f}%" for p in ens[h]]
    detail = latest.pivot_table(index="Ticker", columns=["Horizon", "Model"], values="ProbUp").mul(100).round(0).astype("Int64")
    detail.columns = [f"{DIR_HORIZON_KO[h]} {MODEL_KO[m]}" for h, m in detail.columns]
    detail = detail[[f"{DIR_HORIZON_KO[h]} {MODEL_KO[m]}" for h in hs for m in MODEL_NAMES + ["Ensemble"]]].reset_index().rename(columns={"Ticker": "종목"})
    e = card.loc[card.Model == "Ensemble"].set_index("Horizon")
    cards = "".join(f'<div class="card"><span>{DIR_HORIZON_KO[h]} 예측 적중률</span><strong>{e.loc[h, "AccuracyPct"]:.0f}%</strong>'
        f'<small>무조건 "오른다"면 {e.loc[h, "AlwaysUpPct"]:.0f}% · {int(e.loc[h, "N"]):,}건</small></div>' for h in hs if h in e.index)
    c = card.copy()
    c["Horizon"], c["Model"] = c.Horizon.map(DIR_HORIZON_KO), c.Model.map(MODEL_KO)
    c = c.rename(columns={"Horizon": "기간", "Model": "모델", "N": "건수", "AccuracyPct": "적중률(%)", "AlwaysUpPct": "무조건 오른다(%)",
        "UpCallSharePct": "오름 예측 비중(%)", "UpCallRightPct": "오름 예측 적중(%)", "DownCallRightPct": "내림 예측 적중(%)", "Period": "검증 기간"})
    c = c[["기간", "모델", "적중률(%)", "무조건 오른다(%)", "오름 예측 적중(%)", "내림 예측 적중(%)", "오름 예측 비중(%)", "건수", "검증 기간"]]
    k = cal.copy()
    k["Horizon"] = k.Horizon.map(DIR_HORIZON_KO)
    k = k.rename(columns={"Horizon": "기간", "Band": "AI가 말한 오를 확률", "SaidPct": "평균(%)", "RosePct": "실제로 오른 비율(%)", "N": "건수"})
    y = years.loc[years.Horizon.isin(["1M", "12M"])].copy()
    y["Horizon"] = y.Horizon.map(DIR_HORIZON_KO)
    y = y.rename(columns={"Horizon": "기간", "Year": "예측한 해", "AccuracyPct": "AI 적중률(%)", "AlwaysUpPct": "무조건 오른다(%)"})
    if len(live) and "ModelVersion" in live:
        live = live.loc[live.ModelVersion == DIR_VERSION]  # earlier versions stay in the file, scored apart
    matured = live.loc[pd.to_numeric(live.Correct, errors="coerce").notna()] if len(live) else live
    if len(matured):
        m = matured.assign(Correct=pd.to_numeric(matured.Correct)).groupby(["Horizon", "Model"]).agg(
            건수=("Correct", "size"), 적중률=("Correct", lambda x: 100 * x.mean())).reset_index()
        m["Horizon"], m["Model"] = m.Horizon.map(DIR_HORIZON_KO), m.Model.map(MODEL_KO)
        live_html = table(m.rename(columns={"Horizon": "기간", "Model": "모델", "적중률": "적중률(%)"}))
    else:
        live_html = "<p>아직 기간이 끝난 실시간 예측이 없습니다. 1달 예측은 약 한 달 뒤부터 채점됩니다.</p>"
    start = live.ForecastDate.min() if len(live) else "—"
    return f'''<section><h2>AI 오름·내림 예측</h2>
<p>AI 모델 3개(머신러닝 2개: 그래디언트 부스팅·랜덤 포레스트, 딥러닝 1개: Dense-LSTM)가 종목마다 1·3·6·9·12개월 뒤 가격이 지금보다 <b>오를지 내릴지</b> 예측합니다. 숫자는 AI가 본 <b>오를 확률</b>이고, 50% 이상이면 '오름'입니다.</p>
{honest_verdict(card, cal)}
<div class="scroll">{table(today)}</div>
<details><summary>모델별 오를 확률 보기 (%)</summary><div class="scroll">{table(detail)}</div></details>
<h3>지금까지 얼마나 맞았나 ({BACKTEST_START[:4]}년~, 3개 평균)</h3><div class="cards5">{cards}</div>
<p><b>정직하게 봐야 할 점:</b> 이 기간 주식은 대체로 올랐습니다. 그래서 적중률 옆에 '무조건 오른다고 했다면' 맞았을 비율을 함께 적었습니다. 두 숫자가 비슷하면 AI가 맞힌 것의 대부분은 시장이 오른 덕분입니다. 길게 볼수록 적중률이 높아지는 것도 같은 이유입니다.</p>
<details><summary>모델별 성적표</summary><div class="scroll">{table(c)}</div></details>
<h3>AI가 말한 확률이 실제로 맞았나</h3><p>AI가 "오를 확률 70%"라고 했을 때 실제로 70% 정도 올랐다면 정직한 확률입니다. 실제 비율이 더 낮으면 AI가 자신을 과대평가한 것입니다.</p>
<div class="scroll">{table(k)}</div>
<details><summary>연도별 성적 (1달·1년)</summary><p>하락장(예: 2022년)에는 적중률이 크게 떨어집니다.</p><div class="scroll">{table(y)}</div></details>
<h3>예측 과정</h3><ol><li>입력: 그날 종가까지 알 수 있는 정보만 씁니다. 종목의 최근 수익률·추세·변동성·RSI·MACD·거래량과 시장 지표(S&amp;P 500, 나스닥, 채권, 달러, VIX).</li>
<li>학습: 최근 4년 동안 "N개월 뒤 올랐나"의 결과가 이미 나온 사례만으로 3개 모델을 학습합니다.</li>
<li>검증: {BACKTEST_START[:4]}년부터 3개월마다 다시 학습하며, 그 시점에 알 수 없었던 미래 정보는 쓰지 않습니다.</li>
<li>기록: 매일 예측을 <code>data/direction_live_log.csv</code>에 먼저 남기고, 기간이 지나면 채점합니다. 기록은 고치지 않습니다.</li></ol>
<h3>AI 예측 실시간 기록</h3><p>기록 시작: {start}</p>{live_html}
</section>'''
