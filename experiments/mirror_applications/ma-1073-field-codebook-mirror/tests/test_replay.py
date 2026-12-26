from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from crosscheck import roc, errors, differences, check_selection
from panels import DEV, frozen
from field_report import frontier


class ReplayTests(unittest.TestCase):
    def test_roc_ties_and_missing(self):
        y = np.array([1., 0., 1., 0.])
        self.assertEqual(roc(y, np.array([2, 1, 0, 0.])), .625)
        self.assertIsNone(roc(y[:0], np.empty(0)))
        self.assertIsNone(roc(y[0:1], np.zeros(1)))
        self.assertEqual(roc(y, np.ones(4)), .5)
        self.assertTrue(np.isfinite(errors(y, np.array([1e5, -1e6, 1e9, 1e8]))).all())

    def test_frontier_keeps_equal_rows(self):
        rows = [dict(method=k, auc=auc, cost=b) for k, auc, b in
                [("a", .5, 4), ("b", .5, 4), ("c", .8, 6), ("d", .6, 7)]]
        self.assertEqual(frontier(rows, ["cost", "+auc"]), ["a", "b", "c"])

    def test_mismatched_auc_fails(self):
        y = np.array([0., 1.])
        z = np.zeros(2)
        wrong = dict(n=2, positive=1, auc=.6, loss=np.log(2), remove_user=0., remove_movie=0.)
        with self.assertRaises(AssertionError):
            differences(dict(overall=wrong, aliased=wrong), y, [z, z, z],
                        dict(overall=np.ones(2, bool)), np.ones(2, bool))

    def test_frozen_choice_and_epoch_guard(self):
        import json
        dev, f = json.loads(DEV.read_text()), frozen()
        check_selection(dev, f)
        f["epochs"]["full"] += 1
        with self.assertRaises(AssertionError):
            check_selection(dev, f)


if __name__ == "__main__":
    unittest.main()
