"""Full walk-forward backtest of the site's AI up/down forecasts: 1/3/6/9/12 months x 3 models, 2012~.
Takes about 30 minutes. Prints scorecard, calibration and by-year tables."""
import _setup
import sys, time
from pathlib import Path
import pandas as pd
import daily_US as base, range_US, direction_US as dr
T = tuple(range_US.RANGE_TICKERS.split(","))
out = _setup.out_dir("direction")
prices = base.load_prices(base.Config(tickers=T, start="2006-01-01", offline=_setup.OFFLINE, output=str(out)))
t0 = time.time()
bt = dr.direction_backtest(prices, T)
print("seconds", round(time.time() - t0))
bt.to_csv(out / "data" / "direction_backtest.csv", index=False)
pd.set_option("display.width", 250)
print(dr.scorecard(bt).to_string(index=False))
print(dr.calibration(bt).to_string(index=False))
print(dr.by_year(bt).to_string(index=False))
