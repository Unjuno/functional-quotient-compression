"""Run with python -B -m unittest discover -s tests from the MA directory."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'source'))
import windows


class TestSplit(unittest.TestCase):
    def test_retired_values_never_converted(self):
        valid = [i for i in range(1, 100) if not windows.excluded(i, 7)][:20]
        lines = [f"{u}::7::{4 if j < 18 else 'RETIRED'}::{10+j}".encode()
                 for j, u in enumerate(valid)]
        skip = next(i for i in range(1, 100) if windows.excluded(i, 7))
        chunks, retired = windows.split([f"{skip}::7::EXCLUDED::1".encode(), *lines[::-1]])
        self.assertEqual([len(c) for c in chunks], [10, 2, 2, 2, 2])
        self.assertEqual(retired, 2)
        self.assertEqual([r[1] for c in chunks for r in c], valid[:18])

    def test_development_only(self):
        actual = windows.summarize()
        recorded = json.loads((ROOT / "runs/window_summary.json").read_text())
        self.assertEqual(actual, recorded)
        self.assertTrue(actual["audit_opened"])
        self.assertFalse(actual["audit_eligible"])
        self.assertEqual(actual["retired_rows"], 81053)
        self.assertEqual([r["rows"] for r in actual["windows"]], [405257] + 4 * [81051])
        self.assertEqual([round(r["positive_rate"], 6) for r in actual["windows"]],
                         [0.581438, 0.590752, 0.577069, 0.550752, 0.578549])
        self.assertTrue(windows.P["fresh"]["audit_opened"])
        self.assertFalse(windows.P["fresh"]["eligible"])
