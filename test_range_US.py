"""Invariants for the price-range forecast: no look-ahead, honest coverage, immutable log."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import daily_US as base
import range_US as rng_app


def small_cfg(**kw):
    settings = {"tickers": ("AAPL", "NVDA", "MSFT"), "backtest_sessions": 80,
        "calibration_sessions": 500, "min_calibration": 150, "demo": True, **kw}
    return rng_app.RangeConfig(**settings)


class RangeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = small_cfg()
        cls.prices = base.synthetic_prices([*cls.cfg.tickers, *base.CONTEXT], sessions=900)
        cls.samples, cls.calendar = rng_app.build_samples(cls.prices, cls.cfg.tickers)
        cls.ranges = rng_app.walk_forward_ranges(cls.samples, cls.calendar, cls.cfg)

    def test_target_is_exactly_h_sessions_ahead(self):
        s = self.samples.loc[(self.samples.Ticker == "AAPL") & (self.samples.Horizon == "1M")].reset_index(drop=True)
        row = s.iloc[300]
        i = self.calendar.get_loc(row.Date)
        self.assertEqual(row.TargetDate, self.calendar[i + 21])
        close = self.prices["AAPL"].Close
        self.assertAlmostEqual(row.LogReturn, np.log(close.iloc[i + 21] / close.iloc[i]))

    def test_future_prices_do_not_change_past_ranges(self):
        d = self.calendar[-40]
        changed = {t: f.copy() for t, f in self.prices.items()}
        for t in self.cfg.tickers:
            changed[t].loc[changed[t].index > d, ["Open", "High", "Low", "Close"]] *= 3
        s2, cal2 = rng_app.build_samples(changed, self.cfg.tickers)
        r2 = rng_app.walk_forward_ranges(s2, cal2, self.cfg)
        cols = ["Ticker", "Horizon", "Method", "Level", "Low", "High"]
        a = self.ranges.loc[self.ranges.Date == d, cols].reset_index(drop=True)
        b = r2.loc[r2.Date == d, cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)

    def test_pending_ranges_are_not_scored(self):
        last = self.ranges.loc[self.ranges.Date == self.ranges.Date.max()]
        self.assertTrue((last.Status == "Pending").all())
        self.assertTrue(last.Covered.isna().all())

    def test_coverage_is_near_promise_on_steady_data(self):
        cfg = small_cfg(backtest_sessions=300)
        r = rng_app.walk_forward_ranges(self.samples, self.calendar, cfg)
        scores = rng_app.score(r, ["Method", "Horizon", "Level"])
        for _, row in scores.iterrows():
            self.assertLess(abs(row.CoveragePct - row.TargetPct), 10, row.to_dict())

    def test_guarded_contains_both_methods(self):
        k = ["Date", "Ticker", "Horizon", "Level"]
        r = self.ranges.set_index(k)
        g, f, v = (r.loc[r.Method == m] for m in ["Guarded", "Fixed", "VolScaled"])
        self.assertTrue((g.Low <= f.Low + 1e-9).all() and (g.Low <= v.Low + 1e-9).all())
        self.assertTrue((g.High >= f.High - 1e-9).all() and (g.High >= v.High - 1e-9).all())
        self.assertTrue((self.ranges.Low < self.ranges.Close).all() and (self.ranges.High > self.ranges.Close).all())

    def test_ninety_percent_range_contains_fifty_percent_range(self):
        r = self.ranges.set_index(["Date", "Ticker", "Horizon", "Method"])
        wide, narrow = r.loc[r.Level == 0.9], r.loc[r.Level == 0.5]
        self.assertTrue((wide.Low <= narrow.Low).all() and (wide.High >= narrow.High).all())

    def test_live_log_never_rewrites_earlier_forecasts(self):
        latest = self.ranges.loc[(self.ranges.Date == self.ranges.Date.max()) & (self.ranges.Method == "Guarded")]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.csv"
            first = rng_app.update_live_log(path, latest, "2026-01-01T00:00:00Z")
            altered = latest.assign(Low=1.0, High=2.0)
            second = rng_app.update_live_log(path, altered, "2026-01-02T00:00:00Z")
            self.assertEqual(len(first), len(second))
            pd.testing.assert_series_equal(first.Low, second.Low)
            self.assertTrue((second.RecordedAtUTC == "2026-01-01T00:00:00Z").all())

    def test_live_log_scores_against_the_later_close(self):
        d = self.calendar[-30]
        close = float(self.prices["AAPL"].Close.loc[d])
        later = float(self.prices["AAPL"].Close.iloc[-30 + 5])
        log = pd.DataFrame([
            {"ForecastDate": d.strftime("%Y-%m-%d"), "Ticker": "AAPL", "Horizon": "1W", "H": 5, "Level": .9, "Close": close, "Low": later - 1, "High": later + 1},
            {"ForecastDate": d.strftime("%Y-%m-%d"), "Ticker": "AAPL", "Horizon": "1W", "H": 5, "Level": .5, "Close": close, "Low": later + 1, "High": later + 2},
            {"ForecastDate": self.calendar[-2].strftime("%Y-%m-%d"), "Ticker": "AAPL", "Horizon": "1W", "H": 5, "Level": .9, "Close": close, "Low": 0, "High": 1e9}])
        scored = rng_app.evaluate_live_log(log, self.prices, self.calendar)
        self.assertEqual(scored.TargetDate.iloc[0], self.calendar[-25])
        self.assertEqual(list(scored.Covered.iloc[:2]), [True, False])
        self.assertTrue(pd.isna(scored.Covered.iloc[2]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
