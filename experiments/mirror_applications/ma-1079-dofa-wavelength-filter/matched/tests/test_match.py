import unittest
import torch
import numpy as np
from scipy.spatial import cKDTree
from pathlib import Path
from unittest.mock import patch
from tempfile import TemporaryDirectory

import shared
import holdout
import evaluate
from judge import support
from readouts import pooling, size
from probe import scores
from common import wavelengths, P


class Match(unittest.TestCase):
    def test_lists_are_new(self):
        lists = shared.LISTS
        for k, nm in lists.items():
            self.assertEqual(len(set(nm)), 9)
            self.assertFalse(any(set(nm)==set(wavelengths(t)) for t in ("A","B","train","val")))
            self.assertTrue(set(nm).intersection(P["data"]["held_nm"]))

    def test_cost_scope(self):
        heads = {"1":{"C":{"bytes":10}, "D":{"bytes":20}, "pooled":{"bytes":15}}}
        route = {"matched":{"bytes":2}, "pooled":{"bytes":3}}
        self.assertEqual(size(heads, route, "matched"), 32)
        self.assertEqual(size(heads, route, "pooled"), 18)

    def test_distance_purge(self):
        a, b = cKDTree([[0.,0.,0.]]), cKDTree([[10.,0.,0.]])
        self.assertFalse(holdout.allowed([4.,0.,0.], a, b))
        self.assertFalse(holdout.allowed([9.,0.,0.], a, b))
        self.assertTrue(holdout.allowed([6.,0.,0.], a, b))
        self.assertEqual(holdout.assign("1_1"), holdout.assign("1_1"))

    def test_pooled(self):
        x = torch.eye(10)
        y = torch.arange(10)
        d = {k:(x, y) for k in "CD"}
        h = pooling(d, np.arange(10), .01)
        self.assertTrue(torch.equal(scores(x, h).argmax(1), y))

    def test_support(self):
        a = dict(n=150, spatial_cells=10, per_class={i:1 for i in range(8)})
        self.assertTrue(support(a, .55))
        self.assertFalse(support(a, .549))
        self.assertFalse(support(dict(a, n=149), .9))

    def test_freeze_required_even_if_parent_open(self):
        with patch.object(holdout,"verify_freeze",side_effect=RuntimeError("not yet")), \
                patch.object(holdout,"panels",side_effect=AssertionError("read before freeze")):
            with self.assertRaisesRegex(RuntimeError, "not yet"):
                holdout.sample()

    def test_single_use(self):
        with TemporaryDirectory() as tmp:
            with patch.object(shared, "TRACE", Path(tmp)), patch.object(shared, "verify_freeze"), \
                 patch.object(shared, "digest", return_value="x"), patch.object(shared,"git",return_value="test"):
                shared.open_matched()
                with self.assertRaises(FileExistsError):
                    shared.open_matched()
