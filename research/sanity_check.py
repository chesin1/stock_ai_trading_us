"""Sanity check: plant a feature that knows next month's direction 70% of the time.

If the pipeline is sound, the models must find it and accuracy must jump toward 70%.
If accuracy stays near 55%, the pipeline itself is broken.
"""
import _setup  # noqa: F401  (repo root on the import path)
import sys

import numpy as np

import direction_test as dt

original = dt.add_sector_features


def with_planted_signal(panel, prices, calendar):
    panel, cols = original(panel, prices, calendar)
    rng = np.random.default_rng(7)
    truth = np.sign(panel.ActualReturn.fillna(0).to_numpy())
    flip = rng.random(len(panel)) < 0.30            # wrong 30% of the time
    panel["planted"] = np.where(flip, -truth, truth) + rng.normal(0, 0.5, len(panel))
    return panel, cols + ["planted"]


dt.add_sector_features = with_planted_signal
out = sys.argv[1] if len(sys.argv) > 1 else str(_setup.out_dir("sanity"))
results = dt.run(dt.range_US.RANGE_TICKERS.split(","), 252, out)
r = results.loc[results.Variant == "2_Shared+Sector"]
print(dt.summarize(r)[["Variant", "Model", "EveryDayAcc", "AlwaysUpAcc", "CoveragePct", "ConfidentAcc"]].round(1).to_string(index=False))
