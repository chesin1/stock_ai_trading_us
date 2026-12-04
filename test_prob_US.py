"""Invariants for event probabilities: no look-ahead, consistent ordering, immutable log."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import daily_US as base
import prob_US as pr

TICKERS = ("AAPL", "NVDA", "MSFT")


class ProbTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = base.synthetic_prices([*TICKERS, *base.CONTEXT], sessions=900)
        cls.d, cls.cal = pr.prob_samples(cls.prices, TICKERS, 21)
        cls.dates = cls.cal[-200::5]
        cls.f = pr.prob_forecast(cls.d, cls.cal, cls.dates, window=500, min_pooled=300)

    def test_probabilities_are_valid_and_ordered(self):
        f = self.f
        for e in pr.EVENTS:
            self.assertTrue(f[e].between(0, 1).all(), e)
        self.assertTrue((f.Gain20 <= f.Gain10 + 1e-12).all() and (f.Gain10 <= f.Up + 1e-12).all())
        self.assertTrue((f.Loss20 <= f.Loss10 + 1e-12).all())
        self.assertTrue((f.Up + f.Loss10 <= 1 + 1e-12).all())

    def test_chance_of_rising_is_the_same_for_every_stock(self):
        # Documented on the page: pooled volatility units cannot rank direction.
        self.assertTrue((self.f.groupby("Date").Up.nunique() == 1).all())

    def test_riskier_stock_gets_higher_big_move_odds(self):
        day = self.f.loc[self.f.Date == self.f.Date.max()].set_index("Ticker")
        sig = self.d.loc[self.d.Date == self.f.Date.max()].set_index("Ticker").Sigma
        hi, lo = sig.idxmax(), sig.idxmin()
        self.assertGreater(day.loc[hi, "Loss10"], day.loc[lo, "Loss10"])

    def test_future_prices_do_not_change_past_probabilities(self):
        day = self.dates[10]
        changed = {t: f.copy() for t, f in self.prices.items()}
        for t in TICKERS:
            changed[t].loc[changed[t].index > day, ["Open", "High", "Low", "Close"]] *= 0.3
        d2, cal2 = pr.prob_samples(changed, TICKERS, 21)
        a = pr.prob_forecast(self.d, self.cal, [day], window=500, min_pooled=300).drop(columns="LogRet")
        b = pr.prob_forecast(d2, cal2, [day], window=500, min_pooled=300).drop(columns="LogRet")
        pd.testing.assert_frame_equal(a, b)

    def test_probabilities_match_outcomes_on_steady_data(self):
        overall, _ = pr.prob_check(self.f)
        for row in overall.itertuples():
            self.assertLess(abs(row.PredictedPct - row.HappenedPct), 12, row)

    def test_live_log_is_append_only_and_scored(self):
        latest = self.f.loc[self.f.Date == self.dates[5]].assign(Horizon="1M")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.csv"
            first = pr.append_only(path, pr.live_rows(latest, "t1"), pr.PROB_KEY)
            altered = pr.live_rows(latest.assign(Up=0.99), "t2")
            second = pr.append_only(path, altered, pr.PROB_KEY)
            self.assertEqual(len(first), len(second))
            self.assertTrue((second.RecordedAtUTC == "t1").all())
            scored = pr.score_live(second, self.prices, self.cal)
            row = scored.loc[(scored.Ticker == "AAPL") & (scored.Event == "Up")].iloc[0]
            i = self.cal.get_loc(pd.Timestamp(row.ForecastDate))
            close = self.prices["AAPL"].Close
            self.assertEqual(row.Happened, float(close.iloc[i + 21] > close.iloc[i]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
