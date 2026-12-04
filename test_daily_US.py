"""Focused invariants for target alignment, leakage, and portfolio accounting."""
import unittest
from unittest.mock import patch
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import daily_US as app


class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = app.Config(tickers=("AAPL", "NVDA", "MSFT", "AMD"), demo=True,
            backtest_sessions=63, min_train=126, train_sessions=504,
            validation_sessions=63)
        cls.prices = app.synthetic_prices([*cls.cfg.tickers, *app.CONTEXT], sessions=680)
        cls.panel, cls.calendar, cls.price_cols, cls.full_cols = app.build_panel(cls.prices, cls.cfg)

    def test_user_band_is_relative_to_forecast_price(self):
        # Forecast $120: inclusive band is $114-$126, not $115-$125.
        np.testing.assert_array_equal(app.hit_within_band([0.15, 0.27, 0.20], [.20, .20, .20]), [True, False, True])
        self.assertFalse(app.hit_within_band([0], [-1])[0])
        np.testing.assert_array_equal(app.hit_within_band([.14, .26], [.20, .20]), [True, True])

    def test_structural_corruption_is_quarantined_but_true_jump_is_retained(self):
        frame = pd.DataFrame({"Open": [100, 140, -1], "High": [101, 142, 2], "Low": [99, 139, -2],
            "Close": [100, 141, 1], "Volume": [100, 100, 100]}, index=pd.bdate_range("2025-01-06", periods=3))
        cleaned, events = app.clean_price_frame(frame, "TEST")
        self.assertEqual(cleaned.Close.iloc[1], 141)
        self.assertTrue(cleaned.iloc[2].isna().all())
        self.assertTrue(any(e["Action"] == "retain_and_flag" for e in events))
        self.assertTrue(any(e["Action"] == "quarantine" for e in events))

    def test_conflicting_duplicates_are_not_cherry_picked(self):
        f = pd.DataFrame({"Open": [100, 101], "High": [102, 102], "Low": [99, 99], "Close": [100, 101], "Volume": [100, 100]}, index=pd.to_datetime(["2025-01-06", "2025-01-06"]))
        cleaned, events = app.clean_price_frame(f, "TEST")
        self.assertEqual(len(cleaned), 1)
        self.assertTrue(cleaned.iloc[0].isna().all())
        self.assertTrue(any(e["Issue"] == "conflicting_duplicate" for e in events))

    def test_tolerance_mode_targets_fixed_width_band(self):
        train = pd.DataFrame({"x": np.arange(200) % 2, "ActualReturn": np.r_[np.full(150, .10), np.full(50, -.20)]})
        test = pd.DataFrame({"x": [0]})
        pred = app.tolerance_mode(train, test, ["x"], 200, .05)
        self.assertGreater(pred[0], .05)
        self.assertGreater(np.mean(app.hit_within_band(train.ActualReturn, pred[0])), .7)

    def test_target_matches_exact_trading_session(self):
        g = self.panel.loc[self.panel.Ticker == "AAPL"].reset_index(drop=True)
        i = 100
        self.assertEqual(g.TargetDate.iloc[i], self.calendar[i + self.cfg.horizon])
        expected = self.prices["AAPL"].Close.iloc[i + self.cfg.horizon] / self.prices["AAPL"].Close.iloc[i] - 1
        self.assertAlmostEqual(g.ActualReturn.iloc[i], expected)
        self.assertTrue(g.ActualReturn.tail(self.cfg.horizon).isna().all())

    def test_missing_quotes_are_not_filled_with_other_stock(self):
        prices = {k: v.copy() for k, v in self.prices.items()}
        prices["AAPL"].loc[self.calendar[-10], "Close"] = np.nan
        panel, _, _, _ = app.build_panel(prices, self.cfg)
        row = panel.loc[(panel.Ticker == "AAPL") & (panel.Date == self.calendar[-10])].iloc[0]
        self.assertTrue(pd.isna(row.Close))

    def test_training_and_validation_purge_unmatured_targets(self):
        usable = self.panel.dropna(subset=self.full_cols)
        train, core, val, cutoff = app.split_training(usable, self.calendar[-63], self.calendar, self.cfg)
        self.assertLess(train.TargetDate.max(), self.calendar[-63])
        self.assertLess(core.TargetDate.max(), cutoff)
        self.assertGreaterEqual(val.Date.min(), cutoff)

    def test_future_price_changes_do_not_change_past_features(self):
        old = app.technical_features(self.prices["AAPL"])
        modified = self.prices["AAPL"].copy()
        modified.loc[self.calendar[-40]:, ["Open", "High", "Low", "Close"]] *= 2
        new = app.technical_features(modified)
        pd.testing.assert_frame_equal(old.loc[:self.calendar[-41]], new.loc[:self.calendar[-41]])

    def test_lstm_sequence_includes_signal_day(self):
        seq, ids = app.make_sequences(self.panel, self.price_cols, 20)
        idx = self.panel.loc[(self.panel.Ticker == "AAPL") & (self.panel.Session == 100)].index[0]
        np.testing.assert_allclose(seq[ids[idx]][-1], self.panel.loc[idx, self.price_cols].to_numpy(dtype=float), rtol=1e-6)

    def test_macro_uses_actual_publication_timestamp(self):
        panel = pd.DataFrame({"Date": pd.to_datetime(["2025-01-06", "2025-01-07"]), "Ticker": ["AAPL", "AAPL"]})
        with TemporaryDirectory() as directory:
            path = Path(directory) / "macro.csv"
            pd.DataFrame({"AvailableAt": ["2025-01-07T13:30:00Z"], "macro_cpi": [3.0]}).to_csv(path, index=False)
            result, _ = app.attach_point_in_time_macro(panel, path)
        self.assertTrue(pd.isna(result.macro_cpi.iloc[0]))
        self.assertEqual(result.macro_cpi.iloc[1], 3)

    def test_today_is_not_used_before_us_close(self):
        before = datetime(2026, 12, 3, 15, 59, tzinfo=ZoneInfo("America/New_York"))
        self.assertEqual(app.completed_session_cutoff(before), pd.Timestamp("2026-12-02"))
        after = datetime(2026, 12, 3, 17, 0, tzinfo=ZoneInfo("America/New_York"))
        self.assertEqual(app.completed_session_cutoff(after), pd.Timestamp("2026-12-03"))

    def test_portfolio_uses_each_stock_price_and_next_open(self):
        dates = pd.bdate_range("2025-01-06", periods=4)
        prices = {}
        for t, values in {"AAPL": [100, 100, 110, 120], "NVDA": [200, 200, 180, 160], "SPY": [100, 100, 100, 100]}.items():
            prices[t] = pd.DataFrame({"Open": values, "Close": values}, index=dates)
        predictions = pd.DataFrame([{"Date": d, "Ticker": t, "Model": "Hybrid", "PredictedReturn": .10} for d in dates for t in ["AAPL", "NVDA"]])
        cfg = app.Config(tickers=("AAPL", "NVDA"), horizon=21, fee_bps=0, slippage_bps=0, top_k=2)
        equity, trades, _ = app.simulate(predictions, prices, dates, cfg)
        e = equity.loc[equity.Model == "Hybrid"].reset_index(drop=True)
        self.assertEqual(trades.Date.min(), dates[1])
        self.assertTrue((trades.SignalDate < trades.Date).all())
        self.assertAlmostEqual(e.Equity.iloc[2], 50 * 110 + 25 * 180)
        self.assertAlmostEqual(e.Equity.iloc[3], 50 * 120 + 25 * 160)

    def test_training_audit_and_pending_evaluation(self):
        pred, audit, weights = app.walk_forward(self.panel, self.calendar, self.price_cols, self.full_cols, self.cfg)
        self.assertTrue((audit.CoreMaxTarget < audit.ValidationStart).all())
        self.assertTrue((audit.FitMaxTarget < audit.FoldStart).all())
        pending = pred.loc[pred.Status == "Pending"]
        self.assertFalse(pending.empty)
        self.assertTrue(pending.Within5.isna().all())
        self.assertTrue((pred.loc[pred.Date == pred.Date.max(), "Status"] == "Pending").all())
        self.assertTrue(weights.LocalWeight.between(0, 1).all())
        metrics, _, _, selective = app.evaluate(pred, self.cfg)
        self.assertTrue(metrics.Within5Pct.between(0, 100).all())
        self.assertTrue(selective.CoveragePct.between(0, 100).all())
        self.assertAlmostEqual(metrics.set_index("Model").loc["NoChange", "ReturnMAE_pp"],
            pred.loc[(pred.Model == "NoChange") & (pred.Status == "Evaluated"), "ActualReturn"].abs().mean() * 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
