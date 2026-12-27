import tempfile
import unittest
from pathlib import Path

import torch
from bridge83 import fit, moments, normalize, realize, weight
from data83 import distance, perturb, plan
from io83 import TAGS, load, save
from judge83 import bootstrap, compute, retrieval
from train83 import blocks, classify, confusion, metrics, solve


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.manual_seed(108301)
        cls.q = torch.randn(768, 768) * 0.01
        cls.k = torch.randn_like(cls.q) * 0.01
        cls.data = {tag: fit(cls.q, cls.k, tag) for tag in TAGS}

    def test_effective(self):
        x = torch.randn(2, 4, 768)
        for tag, d in self.data.items():
            for i in (0, 1):
                torch.testing.assert_close(
                    realize(x, d, i, tag), x @ weight(d, i, tag).T, atol=1e-5, rtol=1e-5
                )

    def test_planted(self):
        r = torch.linalg.qr(torch.randn(16, 48, 48)).Q
        k = (r @ self.q.reshape(16, 48, 768)).reshape(768, 768)
        d = fit(self.q, k, "view")
        torch.testing.assert_close(d["mix"], r, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(weight(d, 1, "view"), k)

    def test_orthogonal(self):
        r = self.data["view"]["mix"]
        torch.testing.assert_close(r.mT @ r, torch.eye(48).expand(16, -1, -1))

    def test_same_size(self):
        n = lambda k: sum(x.numel() for x in self.data[k].values())
        self.assertEqual(n("lowrank"), n("view"))
        self.assertEqual(n("free"), n("view"))
        self.assertEqual(n("rank60"), n("private"))
        self.assertEqual(
            compute("rank60")["bridge_macs"], compute("private")["bridge_macs"]
        )
        self.assertEqual(
            compute("lowrank")["bridge_macs"], compute("view")["bridge_macs"]
        )

    def test_geometry(self):
        self.assertAlmostEqual(distance([(0, 0)], [(0, 0)]), 0)
        self.assertGreater(distance([(1, 0)], [(0, 0)]), 100)

    def test_counts(self):
        y = torch.zeros(1, 64, 64, dtype=torch.long)
        y[:, 0:8, 8:16] = 1
        y[:, 1, 1] = -1
        p = torch.zeros(1, 64, dtype=torch.bool)
        p[0, 1] = True
        c = confusion(y, p)
        self.assertEqual(c.tolist(), [[[4031, 0], [0, 64]]])
        self.assertEqual(metrics(c)["miou"], 1)
        self.assertEqual(blocks(y)[0, 1].sum().item(), 64)

    def test_null(self):
        x = torch.randn(2, 64, 768)
        y = torch.zeros(2, 64, 64)
        model = solve(x, y, 0.1)
        model["threshold"] = 0.5
        self.assertFalse(classify(x, model).any())

    def test_retrieval(self):
        x = torch.eye(8)
        r = retrieval({"sar": x, "opt": x})
        self.assertEqual(r["sar_r1"], 1)
        self.assertEqual(r["opt_r5"], 1)

    def test_nuisance(self):
        raw = {
            "s1": torch.zeros(4, 2, 64, 64),
            "s2": torch.arange(4 * 72).reshape(4, 1, 1, 72),
        }
        e = ["a", "a", "b", "b"]
        self.assertEqual(perturb(raw, e, "shift")[1][0, 0, 0, 0], 8)
        self.assertEqual(
            perturb(raw, e, "mismatch")[1][:, 0, 0, 0].tolist(), [72, 0, 216, 144]
        )
        a = perturb(raw, e, "noise1")[0]
        self.assertTrue(torch.equal(a, perturb(raw, e, "noise1")[0]))
        self.assertFalse(torch.equal(a, perturb(raw, e, "noise2")[0]))

    def test_normalization(self):
        a, b = torch.randn(2, 2, 64, 64), torch.randn(2, 12, 64, 64)
        x, y = normalize(a, b, moments(a, b))
        self.assertTrue(all(v.min() >= 0 and v.max() <= 1 for v in [x, y]))

    def test_paired(self):
        x = torch.ones(6, 2, 2, dtype=torch.long)
        d = bootstrap({"view": x, "native": x}, list("aabbcc"))
        self.assertEqual(d["native"]["ci"], [0.0, 0.0])

    def test_inventory(self):
        p = plan()
        self.assertEqual([len(p[k]) for k in ["train", "dev", "test"]], [58, 18, 57])
        self.assertEqual({r["gap"] for r in p["test"]}, {0, 2})

    def test_axis(self):
        f = torch.zeros(1, 64, 768)
        f[0, :, 0] = 2
        w = torch.zeros(768)
        w[0] = 1
        h = {"mean": torch.zeros(768), "w": w, "bias": 0, "threshold": 0.5}
        self.assertTrue(classify(f, h).all())
        self.assertFalse((torch.nn.functional.normalize(f, dim=1) @ w > 0.5).any())

    def test_confirmation(self):
        p = plan()
        self.assertEqual(len(p["confirm"]), 37)
        self.assertFalse({v["id"] for v in p["test"]} & {v["id"] for v in p["confirm"]})

    def test_serialization(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "bank.st"
            rec = save(path, self.data["view"], {"tag": "view"})
            self.assertEqual(rec["bytes"], path.stat().st_size)
            self.assertTrue(
                torch.equal(load(rec, path.parent)[0]["mix"], self.data["view"]["mix"])
            )
            path.write_bytes(b"x")
            with self.assertRaises(AssertionError):
                load(rec, path.parent)
