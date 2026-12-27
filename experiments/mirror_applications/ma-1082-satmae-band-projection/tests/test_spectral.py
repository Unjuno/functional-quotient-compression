import functools
import operator
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from develop import ids, predict, ridge, score
from metrics82 import SEEDS, bootstrap, judge
from shared82 import GROUPS, TAGS, load, save
from spectral import effective, encode, flat, kernel, prepare, project
from torch.nn import functional as F


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(108207)
        cls.x = torch.randn(2, 10, 16, 16)
        cls.w = torch.randn(2, 768, 4, 8, 8) * 0.02
        cls.s = torch.randn(768, 2, 8, 8) * 0.02
        cls.b = torch.randn(3, 768)

    def params(self, k):
        return {**encode(self.w, k), "swir": self.s, "bias": self.b}

    def test_channels(self):
        self.assertEqual(sorted(functools.reduce(operator.iadd, GROUPS, [])), list(range(10)))

    def test_flat(self):
        self.assertTrue(torch.equal(self.w[0], kernel(flat(self.w[0]))))

    def test_realizations(self):
        for k in TAGS:
            with self.subTest(k=k):
                d = self.params(k)
                out = project(self.x, d, k)
                for j, g in enumerate(GROUPS):
                    ref = F.conv2d(
                        self.x[:, g], effective(d, k, j), self.b[j], stride=8
                    )
                    torch.testing.assert_close(
                        out[:, j], ref.flatten(2).transpose(1, 2), atol=2e-5, rtol=1e-5
                    )

    def test_planted(self):
        q = torch.linalg.qr(torch.randn(4, 4)).Q
        x = self.w[0]
        y = kernel(flat(x) @ q)
        v = encode(torch.stack([x, y]), "view")
        torch.testing.assert_close(v["q"], q)
        torch.testing.assert_close(effective(v, "view", 1), y)

    def test_orthogonal(self):
        q = self.params("view")["q"]
        torch.testing.assert_close(q.T @ q, torch.eye(4))

    def test_serialized(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "a.st"
            rec = save(path, self.params("view"), {"tag": "view"})
            self.assertEqual(rec["bytes"], path.stat().st_size)
            self.assertEqual(load(rec, path.parent)[1]["tag"], "view")
            path.write_bytes(path.read_bytes()[:-1])
            with self.assertRaises(AssertionError):
                load(rec, path.parent)

    def test_sampling(self):
        y = torch.arange(10).repeat_interleave(24)
        for s in SEEDS[1:]:
            idx = ids(y, int(s))
            self.assertEqual(len(idx.unique()), 160)
            self.assertEqual(torch.bincount(y[idx]).tolist(), [16] * 10)

    def test_classifier(self):
        y = torch.arange(10)
        self.assertTrue(
            torch.equal(predict(torch.eye(10), ridge(torch.eye(10), y, 1)), y)
        )
        self.assertEqual(score(y, y)["macro_f1"], 1)
        self.assertEqual(score(y, y.roll(1))["macro_f1"], 0)

    def test_bootstrap(self):
        y = np.arange(10)
        ci, _ = bootstrap(y, {"view": y, "other": y}, list("abcdeabcde"))
        self.assertEqual(ci["other"], [0, 0])

    def test_preprocess(self):
        raw = torch.zeros(1, 13, 64, 64)
        raw[:, 12] = 2
        z = prepare(raw, torch.stack((torch.zeros(10), torch.ones(10))).double())
        self.assertEqual(z.shape, (1, 10, 96, 96))
        self.assertGreater(float(z[:, 7].min()), 0.999)

    def test_judge(self):
        facts = {
            "n": 190,
            "per_class": dict.fromkeys(range(10), 19),
            "spatial_cells": 18,
        }
        ci = {k: [0.01, 0.02] for k in TAGS}
        rows = [
            {
                "method": k,
                "seed": s,
                "macro_f1": 0.8 if k == "view" else 0.79,
                "patch_bytes": 2 if k == "native" else 1,
                "total_bytes": 20 if k == "native" else 19,
                "full_ms": 1,
            }
            for k in TAGS
            for s in SEEDS
        ]
        self.assertEqual(judge(rows, ci, facts)["decision"], "PASS")
        ci["tie"] = [-0.1, 0.02]
        self.assertEqual(judge(rows, ci, facts)["decision"], "PROMISING")
        rows[0]["macro_f1"] = 0.9
        self.assertEqual(judge(rows, ci, facts)["decision"], "FAIL")
        facts["n"] = 2
        self.assertEqual(judge(rows, ci, facts)["decision"], "NOT ESTABLISHED")
