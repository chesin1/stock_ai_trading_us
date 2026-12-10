"""Invariants for AI up/down forecasts: no look-ahead, honest scoring, immutable log."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import daily_US as base
import direction_US as dr

TICKERS = ("AAPL", "NVDA", "MSFT", "AMD")
ONE = {"1M": 21}


class DirectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = base.synthetic_prices([*TICKERS, *base.CONTEXT], sessions=900)
        cls.cal = cls.prices["SPY"].index
        cls.day = cls.cal[600]
        cls.bt = dr.direction_backtest(cls.prices, TICKERS, start=cls.day, retrain=21, horizons=ONE)

    def test_three_models_and_their_average(self):
        self.assertEqual(set(self.bt.Model), set(dr.MODEL_NAMES) | {"Ensemble"})
        w = self.bt.pivot_table(index=["Date", "Ticker"], columns="Model", values="ProbUp")
        np.testing.assert_allclose(w.Ensemble, w[dr.MODEL_NAMES].mean(axis=1))
        self.assertTrue(self.bt.ProbUp.between(0, 1).all())

    def test_future_prices_do_not_change_past_calls(self):
        changed = {t: f.copy() for t, f in self.prices.items()}
        for t in TICKERS:
            changed[t].loc[changed[t].index > self.day, ["Open", "High", "Low", "Close"]] *= 2.5
        bt2 = dr.direction_backtest(changed, TICKERS, start=self.day, retrain=21, horizons=ONE)
        cols = ["Date", "Ticker", "Model", "ProbUp"]
        a = self.bt.loc[self.bt.Date == self.day, cols].reset_index(drop=True)
        b = bt2.loc[bt2.Date == self.day, cols].reset_index(drop=True)
        pd.testing.assert_frame_equal(a, b)

    def test_scoring_matches_actual_moves(self):
        row = self.bt.iloc[0]
        close = self.prices[row.Ticker].Close
        i = self.cal.get_loc(row.Date)
        rose = close.iloc[i + 21] > close.iloc[i]
        self.assertEqual(row.Correct, (row.ProbUp >= .5) == rose)
        card = dr.scorecard(self.bt)
        self.assertTrue(card.AccuracyPct.between(0, 100).all())
        ens = card.loc[card.Model == "Ensemble"].iloc[0]
        self.assertAlmostEqual(ens.AlwaysUpPct, 100 * (self.bt.loc[self.bt.Model == "Ensemble"].ActualReturn > 0).mean())

    def test_latest_predicts_every_stock_without_outcomes(self):
        latest = dr.direction_latest(self.prices, TICKERS, horizons=ONE)
        self.assertEqual(set(latest.Ticker), set(TICKERS))
        self.assertTrue(latest.ActualReturn.isna().all())
        self.assertEqual(latest.Date.nunique(), 1)

    def test_reasons_explain_the_same_chance_as_published(self):
        why = []
        latest = dr.direction_latest(self.prices, TICKERS, horizons=ONE, reasons=why)
        why = pd.concat(why, ignore_index=True)
        ens = latest.loc[latest.Model == "Ensemble"].set_index("Ticker").ProbUp
        for t, g in why.groupby("Ticker"):
            self.assertEqual(list(g.Rank), [0, 1, 2, 3, 4, 5])             # market row + top 5
            self.assertEqual(g.Feature.iloc[0], "market")
            self.assertFalse(g.Feature.iloc[1:].str.startswith(("ctx_", "stock_")).any())
            np.testing.assert_allclose(g.ProbUp, ens[t])                   # same models, same chance
            own = g.Delta.iloc[1:].abs().to_numpy()
            self.assertTrue((np.diff(own) <= 1e-12).all())                 # biggest first

    def test_live_log_is_append_only_and_scored(self):
        import prob_US
        latest = self.bt.loc[self.bt.Date == self.day].copy()
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.csv"
            first = prob_US.append_only(path, dr.live_log_rows(latest, "t1"), dr.DIR_KEY)
            second = prob_US.append_only(path, dr.live_log_rows(latest.assign(ProbUp=.99, Call="Up"), "t2"), dr.DIR_KEY)
            self.assertEqual(len(first), len(second))
            self.assertTrue((second.RecordedAtUTC == "t1").all())
            scored = dr.score_live(second, self.prices, self.cal)
            merged = scored.merge(latest.assign(ForecastDate=latest.Date.dt.strftime("%Y-%m-%d")), on=["ForecastDate", "Ticker", "Model"])
            self.assertTrue(((merged.Rose == 1) == (merged.ActualReturn > 0)).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
