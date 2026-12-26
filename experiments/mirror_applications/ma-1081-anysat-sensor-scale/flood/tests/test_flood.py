import tempfile
from pathlib import Path
from unittest import TestCase, mock

import frozen
import numpy as np
import torch
from events import channels, integrity, km, plan
from frozen import ALL, ALT, TAGS, cells
from heads import highpass
from readout import Probe, dispatch, fold, restore_policy, save_policy
from representation import moments, norm
from water import count, design, stats, train


class Sampling(TestCase):
    def test_membership(self):
        sel = plan()["sites"]
        self.assertEqual([len(sel[k]) for k in ["train", "dev", "test"]], [64, 24, 60])
        self.assertEqual(len({x["id"] for p in sel.values() for x in p}), 148)
        self.assertEqual(len({x["event"] for p in sel.values() for x in p}), 10)
        self.assertTrue(all("Mekong" not in x["id"] for p in sel.values() for x in p))
        self.assertAlmostEqual(km((0, 1), (0, 0)), 111.19492664, places=5)

    def test_guard(self):
        with (
            tempfile.TemporaryDirectory() as td,
            mock.patch.object(frozen, "OPEN", Path(td) / "missing"),
            self.assertRaises(RuntimeError),
        ):
            cells("test")
        for r in [2, 4]:
            for split in ["train", "dev"]:
                with self.assertRaises(ValueError):
                    frozen.allowed(split, r, "s1")
        with self.assertRaises(ValueError):
            design("test")

    def test_transport(self):
        integrity(b"hello", {"bytes": 5, "md5": "XUFAKrxLKna5cZ2REBfFkg=="})
        with self.assertRaises(ValueError):
            integrity(b"HELLO", {"bytes": 5, "md5": "XUFAKrxLKna5cZ2REBfFkg=="})

    def test_sensor_channels(self):
        opt = np.arange(13)[:, None, None] * np.ones((1, 24, 24))
        self.assertEqual(
            channels("s2", opt)[:, 0, 0].tolist(),
            [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 11.0, 12.0],
        )
        rad = np.zeros((2, 24, 24))
        rad[0] = -10
        rad[1, 0, 0] = -20
        rad[1, 0, 1] = np.nan
        z = channels("s1", rad)
        self.assertEqual(float(z[2, 0, 0]), 0.5)
        self.assertEqual(float(z[2, 0, 1]), -10000.0)

    def test_persistent_calibration(self):
        x = torch.randn(6, 1, 3, 24, 24)
        stats = moments({"s1": x, "s2": x.repeat(1, 1, 4, 1, 1)})
        batch = norm(x, stats, "s1", 1)
        self.assertLess(float(batch.mean().abs()), 1e-6)
        self.assertTrue(torch.equal(batch[:1], norm(x[:1], stats, "s1", 1)))
        self.assertGreater(float(norm(x + 30, stats, "s1", 3).mean()), 10.0)


class Binary(TestCase):
    def test_empty_class(self):
        y = torch.tensor([[[-1, 0], [0, 1]], [[1, 1], [1, 1]]])
        z = torch.tensor([[[1, 0], [1, 1]], [[1, 1], [1, 1]]])
        cm = count(y, z)
        self.assertEqual(int(cm.sum()), 7)
        m, w, f = stats(cm)
        np.testing.assert_allclose(m, [0.5, 1])
        np.testing.assert_allclose(w, [0.5, 1])
        np.testing.assert_allclose(f, [2 / 3, 1])

    def test_same_initialization(self):
        x = torch.randn(1, 4, 4, 1536)
        first = Probe("native", 4)(x, "s1", 1)
        for tag in TAGS:
            net = Probe(tag, 4)
            for s, r in cells("train"):
                self.assertTrue(torch.equal(net(x, s, r), first))

    def test_real_reparameterization(self):
        x = torch.randn(2, 3, 3, 1536)
        net = Probe("view", 10)
        with torch.no_grad():
            net.gain.normal_()
        other = fold(net)
        for s in ["s1", "s2"]:
            for r in range(1, 5):
                y = net(x, s, r)
                torch.testing.assert_close(y, other(x, s, r, "folded"), atol=3e-6, rtol=2e-5)
                self.assertTrue(torch.equal(net(x, s, r, "zero"), net(x, s, 1)))
        self.assertEqual(
            sum(t.numel() for t in other.parameters()), sum(t.numel() for t in net.parameters())
        )

    def test_intervention(self):
        self.assertEqual(dispatch("view", "swap", "s1", 2), (1, 0.5))
        self.assertEqual(dispatch("view", "fixed", "s2", 4), (1, 1.0))
        self.assertEqual(dispatch("private", "interpolate", "s1", 4), (0, 1.5))
        with self.assertRaises(ValueError):
            dispatch("direct", "zero", "s1", 2)
        h = Probe("private", 101)
        with torch.no_grad():
            h.weight.zero_()
            h.bias.copy_(torch.arange(4).float())
        z = torch.ones(1, 1, 1, 1536)
        self.assertEqual(float(h(z, "s1", 2).detach()), 0.0)
        self.assertEqual(float(h(z, "s2", 4, "interpolate").detach()), 3.5)

    def test_file(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            for k in ALL:
                p = Probe(ALT.get(k, k), 5)
                out = save_policy(p, k, 5, folder)
                model, policy = restore_policy(out, folder)
                self.assertEqual(k, policy)
                self.assertEqual(out, save_policy(model, k, 5, folder))
                path = folder / out["file"]
                path.write_bytes(path.read_bytes()[:-1])
                with self.assertRaises(ValueError):
                    restore_policy(out, folder)

    def test_learning(self):
        x = {k: torch.randn(8, 3, 3, 1536) for k in cells("train")}
        dx = {k: highpass(v) for k, v in x.items()}
        y = torch.randint(-1, 2, (8, 3, 3))
        seen = set()
        for k in TAGS:
            p, rec = train(k, 77, (y, x, dx), 2)
            q, copy = train(k, 77, (y, x, dx), 2)
            self.assertEqual(rec["loss"], copy["loss"])
            for c, z in x.items():
                self.assertTrue(torch.equal(p(z, *c), q(z, *c, dx=dx[c])))
            seen.add(rec["order"])
        self.assertEqual(len(seen), 1)
