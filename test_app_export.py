"""The app's data file: valid JSON (no NaN), every section present, picks and stocks filled."""
import json
import shutil
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import app_export


class AppExportTests(unittest.TestCase):
    def test_export_from_the_daily_files(self):
        with TemporaryDirectory() as tmp:
            data = Path(tmp) / "data"
            shutil.copytree("data", data, ignore=shutil.ignore_patterns("range_backtest.csv", "stock_macro_merged.csv"))
            path = app_export.export(data)
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("NaN", text)
            app = json.loads(text)
            self.assertEqual(set(app), {"generatedAt", "asOf", "repo", "picks", "stocks", "checks"})
            self.assertTrue(app["stocks"] and all(s["up"]["1M"]["Ensemble"] is not None for s in app["stocks"]))
            if app["picks"]["current"]:
                tops = [r for r in app["picks"]["current"]["ranking"] if r["group"] == "Top"]
                self.assertEqual(len(tops), 5)
            self.assertTrue(app["checks"]["direction"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
