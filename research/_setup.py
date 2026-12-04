"""Run research scripts from the repository root: python research/<script>.py
Adds the repository root to the import path so daily_US, range_US, direction_US ... can be imported.
Downloaded prices are cached in cache/price_only (same as the site); outputs go to research/out/ (not committed).
Add --offline to reuse cached prices without downloading."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OFFLINE = "--offline" in sys.argv
if OFFLINE:
    sys.argv.remove("--offline")
OUT = ROOT / "research" / "out"


def out_dir(name):
    d = OUT / name
    (d / "data").mkdir(parents=True, exist_ok=True)
    return d
