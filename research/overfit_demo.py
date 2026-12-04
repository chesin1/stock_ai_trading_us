"""Tune on 2012-2019 (answers visible), then apply unchanged to 2020+ (unseen)."""
import sys, warnings
from pathlib import Path
warnings.filterwarnings("ignore")
import _setup
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
import daily_US as base, range_US, direction_US as dr

T = tuple(range_US.RANGE_TICKERS.split(","))
out = _setup.out_dir("overfit")
prices = base.load_prices(base.Config(tickers=T, start="2006-01-01", offline=_setup.OFFLINE, output=str(out)))
rows = []
for hname in ["1M", "12M"]:
    usable, cal, cols = dr.horizon_panel(prices, T, dr.DIR_HORIZONS[hname])
    usable = usable.loc[usable.ActualReturn.notna()]
    tr = usable.loc[(usable.Date >= "2012-01-01") & (usable.TargetDate < "2020-01-01")]
    te = usable.loc[usable.Date >= "2020-02-01"]
    ytr, yte = tr.Up.to_numpy().astype(int), te.Up.to_numpy().astype(int)
    mu, sd = tr[cols].mean(), tr[cols].std().replace(0, 1)
    Xtr, Xte = ((tr[cols] - mu) / sd).to_numpy(), ((te[cols] - mu) / sd).to_numpy()
    acc = lambda p, y: 100 * (p == y).mean()

    # A) KDA-style weight tuning: try 5000 weight sets (3-5 indicators each), keep the best on the past
    rng = np.random.default_rng(0)
    best = (-1, None, None)
    for _ in range(5000):
        w = np.zeros(len(cols)); k = rng.integers(3, 6)
        w[rng.choice(len(cols), k, replace=False)] = rng.normal(size=k)
        s = Xtr @ w
        for q in np.linspace(0.05, 0.6, 12):  # also tune the cut-off
            cut = np.quantile(s, q); a = acc((s > cut).astype(int), ytr)
            if a > best[0]: best = (a, w, cut)
    a_tr, w, cut = best
    a_te = acc((Xte @ w > cut).astype(int), yte)
    rows.append([hname, "A 비중 조정(5000번 시도 중 최고)", a_tr, a_te])

    # B) Memorizing model: unlimited-depth forest, scored on the same past it learned from
    rf = RandomForestClassifier(n_estimators=200, min_samples_leaf=1, max_features=0.5, n_jobs=-1, random_state=0).fit(Xtr, ytr)
    rows.append([hname, "B 과거 암기형 AI(깊은 랜덤 포레스트)", acc(rf.predict(Xtr), ytr), acc(rf.predict(Xte), yte)])

    # C) Per-stock memorization: each stock gets its own memorizing model
    ptr, pte = np.zeros(len(tr), int), np.zeros(len(te), int)
    for t in T:
        a, b = (tr.Ticker == t).to_numpy(), (te.Ticker == t).to_numpy()
        m = RandomForestClassifier(n_estimators=100, min_samples_leaf=1, n_jobs=-1, random_state=0).fit(Xtr[a], ytr[a])
        ptr[a], pte[b] = m.predict(Xtr[a]), m.predict(Xte[b])
    rows.append([hname, "C 종목별 암기형 AI", acc(ptr, ytr), acc(pte, yte)])
    rows.append([hname, "기준: 무조건 오른다", 100 * ytr.mean(), 100 * yte.mean()])
    print(hname, "train rows", len(tr), "test rows", len(te), "best weights on:", [c for c, x in zip(cols, w) if x != 0], flush=True)

r = pd.DataFrame(rows, columns=["기간", "방법", "과거(2012-2019, 정답 보고 조정)", "미래(2020~, 처음 보는 데이터)"])
pd.set_option("display.width", 250)
print(r.round(1).to_string(index=False))
r.to_csv(out / "overfit_result.csv", index=False, encoding="utf-8-sig")
