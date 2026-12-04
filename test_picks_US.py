"""Invariants for monthly AI picks: record first, trade after, never rewrite, honest scoring."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

import daily_US as base
import picks_US as pk
import prob_US


class PicksTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prices = base.synthetic_prices([*pk.PICK_UNIVERSE, *base.CONTEXT], sessions=900)
        cls.cal = cls.prices["SPY"].index
        cls.usable, _, cls.cols = pk.dr.horizon_panel(cls.prices, pk.PICK_UNIVERSE, pk.H)
        cls.day = cls.cal[600]
        cls.ranked = pk.rank_day(cls.usable, cls.cols, cls.cal, cls.day)
        cls.closes = pk.closes_frame(cls.prices, cls.cal)

    def test_ranking_has_five_top_and_five_bottom(self):
        r = self.ranked
        self.assertEqual(len(r), 20)
        self.assertEqual((r.Group == "Top").sum(), 5)
        self.assertEqual((r.Group == "Bottom").sum(), 5)
        self.assertTrue(r.ProbUp.is_monotonic_decreasing)

    def test_future_prices_do_not_change_the_ranking(self):
        changed = {t: f.copy() for t, f in self.prices.items()}
        for t in pk.PICK_UNIVERSE:
            changed[t].loc[changed[t].index > self.day, ["Open", "High", "Low", "Close"]] *= 3
        u2, _, c2 = pk.dr.horizon_panel(changed, pk.PICK_UNIVERSE, pk.H)
        pd.testing.assert_frame_equal(self.ranked, pk.rank_day(u2, c2, self.cal, self.day))

    def test_decides_at_month_end_or_catch_up_only_once(self):
        empty = pd.DataFrame()
        self.assertTrue(pk.should_decide("2026-01-30", empty))      # last weekday of January
        self.assertFalse(pk.should_decide("2026-01-15", empty))     # mid-month
        self.assertTrue(pk.should_decide("2026-02-03", empty))      # missed month-end: catch up
        log = pd.DataFrame({"HoldMonth": ["2026-02"], "Ticker": ["AAPL"]})
        self.assertFalse(pk.should_decide("2026-01-30", log))       # already recorded for February
        self.assertFalse(pk.should_decide("2026-02-03", log))

    def test_trade_starts_after_the_record_and_scores_match_prices(self):
        rec_day = self.cal[600]
        log = pk.decision_rows(self.ranked, self.cal[599], rec_day.strftime("%Y-%m-%dT21:00:00Z"))
        log2 = pk.decision_rows(self.ranked.assign(ProbUp=self.ranked.ProbUp[::-1].values), self.cal[620],
                                self.cal[620].strftime("%Y-%m-%dT21:00:00Z"))
        log2["HoldMonth"] = "next"
        m = pk.score_months(pd.concat([log, log2]), self.closes, self.cal)
        first = m.iloc[0]
        self.assertEqual(pd.Timestamp(first.Entry), self.cal[601])   # strictly after the record day
        self.assertEqual(pd.Timestamp(first.Exit), self.cal[621])
        top = log.loc[log.Group == "Top", "Ticker"]
        want = (self.closes.loc[self.cal[621], top] / self.closes.loc[self.cal[601], top] - 1).mean()
        self.assertAlmostEqual(first.Top5, want)
        self.assertTrue(m.iloc[-1].Open)

    def test_live_log_is_append_only(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "log.csv"
            a = prob_US.append_only(path, pk.decision_rows(self.ranked, self.day, "t1"), pk.PICK_KEY)
            b = prob_US.append_only(path, pk.decision_rows(self.ranked.assign(ProbUp=0.99), self.day, "t2"), pk.PICK_KEY)
            self.assertEqual(len(a), len(b))
            self.assertTrue((b.RecordedAtUTC == "t1").all())

    def test_summary_and_verdict_are_honest_about_little_data(self):
        sim = pk.simulate(self.prices, self.usable, self.cols, self.cal, start=str(self.cal[500].date()))
        m = pk.score_months(sim, self.closes, self.cal, simulated=True)
        s = pk.summary(m)
        self.assertEqual(s["Months"], (~m.Open).sum())
        self.assertTrue(-1 <= s["IC"] <= 1)
        self.assertIn("이릅니다", pk.verdict({"Months": 3}))
        self.assertIn("운과 구별", pk.verdict({"Months": 12, "ExcessT": 0.5}))
        r = pk.random_check(m, self.closes, draws=200)
        self.assertTrue(0 <= r <= 100)


if __name__ == "__main__":
    unittest.main(verbosity=2)
