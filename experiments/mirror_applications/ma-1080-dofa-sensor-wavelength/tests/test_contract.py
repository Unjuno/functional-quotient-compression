import unittest
from unittest import mock

import numpy as np
import torch

import settings
from scenes import target, partition, normalize, radiometry, panel
from spectral import wrap, alignment, transform, rotate, calibration_lists, nm_for, D, S, Stem, packgen
from readout import confusion, miou, fit, logits, choose_indices
from clock80 import mac
from tempfile import TemporaryDirectory
from pathlib import Path


class Boundaries(unittest.TestCase):
    def test_ids(self):
        groups = partition()
        self.assertEqual([len(g) for g in groups.values()], [213, 39, 110])
        self.assertEqual([len(set(s for t, s in g)) for g in groups.values()], [16, 4, 9])
        seen = {}
        for key, group in groups.items():
            for tile, scene in group:
                self.assertEqual(seen.setdefault(scene, key), key)
        self.assertEqual(len(set(t for g in groups.values() for t, s in g)), 362)

    def test_closed(self):
        with mock.patch.object(settings, "MARK", Path("does-not-exist")):
            with self.assertRaises(RuntimeError):
                panel("audit", "test")
        with self.assertRaises(ValueError):
            panel("train", "test")
        with self.assertRaises(ValueError):
            panel("dev", "test")

    def test_no_fitted_held_cell(self):
        self.assertEqual(nm_for("L", "fit"), [480, 560, 870])
        self.assertEqual(nm_for("S", "fit"), [490, 665, 842])
        self.assertEqual(nm_for("L", "test"), [480, 650, 870])
        self.assertEqual(nm_for("S", "test"), [490, 560, 842])
        self.assertEqual(len(calibration_lists()), 30)
        self.assertTrue(
            all(650 not in row and not (490 in row and 560 in row) for row in calibration_lists())
        )
        x = {k: torch.randn(3, 3, 9, 9) for k in ("L", "S")}
        stats = radiometry(x)
        torch.testing.assert_close(stats[1, 0], x["L"][:, 1].mean())
        torch.testing.assert_close(stats[2, 0], x["S"][:, 1].mean())
        z = normalize(x, stats, "test")
        torch.testing.assert_close(z["S"][:, 1], (x["S"][:, 1] - stats[1, 0]) / stats[1, 1])

    def test_compiled_limits(self):
        with TemporaryDirectory() as folder:
            p = Path(folder) / "stem.st"
            packgen(
                p,
                "compiled",
                {"L.w": torch.ones(2), "L.b": torch.ones(1)},
                catalog={"L": nm_for("L", "test")},
            )
            stem = Stem(p, settings.SENSORS)
            self.assertEqual(float(stem("L", "test")[0].sum()), 2)
            with self.assertRaises(ValueError):
                stem("L", "fit")


class Mechanism(unittest.TestCase):
    def test_exact_pair_rotation(self):
        a = torch.randn(2, 30, 16)
        angle = torch.linspace(-2.5, 2.5, 16).view(2, -1)
        b = rotate(a, angle)
        stats = alignment(a, b)
        torch.testing.assert_close(stats["angle"], angle)
        torch.testing.assert_close(rotate(a, angle * 0.5), rotate(b, -angle * 0.5))
        torch.testing.assert_close(b.norm(dim=-1), a.norm(dim=-1))
        torch.testing.assert_close(
            wrap(torch.tensor([3.2, -3.2])), torch.tensor([3.2 - 2 * np.pi, -3.2 + 2 * np.pi])
        )

    def test_inversion(self):
        a = torch.randn(3, 30, 16)
        state = {"angle": torch.randn(2, 8)}

        def apply(x, style):
            return transform(x, style, state, "L", [480, 650, 870], 1, [480, 560, 650, 870])

        torch.testing.assert_close(apply(apply(a, "mirror"), "reverse"), a)
        self.assertGreater(float((apply(a, "mirror") - a).norm()), 1.0)

    def test_diagonal(self):
        a = torch.randn(2, 10, 12)
        stats = alignment(a, 2 * a)
        torch.testing.assert_close(stats["log_gain"].exp(), torch.full((2, 12), np.sqrt(2.0)))
        torch.testing.assert_close(stats["angle"], torch.zeros_like(stats["angle"]))
        z = alignment(a, a)
        for sensor in ("L", "S"):
            v = z["linear_" + sensor]
            torch.testing.assert_close(v, torch.eye(2).expand_as(v))

    def test_kernels(self):
        a = torch.randn(3, S * D)
        keys = dict(
            log_gain=torch.zeros(2, D),
            mid=torch.zeros(D // 2),
            angle=torch.zeros(2, D // 2),
            linear_S=torch.eye(2).expand(2, D // 2, 2, 2),
        )
        for style in ["mirror", "reverse", "stationary", "free", "gate"]:
            y = transform(a, style, keys, "S", [490, 560, 842], -1, [490, 560, 665, 842])
            torch.testing.assert_close(y, a)

    def test_proxy(self):
        self.assertLess(mac("gate")["generator_mac"], mac("mirror")["generator_mac"])
        self.assertLess(mac("mirror")["generator_mac"], mac("native")["generator_mac"])
        self.assertEqual(mac("compiled")["generator_mac"], 0)


class Segmentation(unittest.TestCase):
    def test_count(self):
        label = np.random.default_rng(1080).integers(0, 7, size=(384, 384), dtype=np.uint8)
        label[100:260, 230:] = 255
        y = torch.from_numpy(target(label))[None]
        p = torch.arange(64).remainder(7)[None]
        c, t = confusion(p, y, torch.zeros(1, dtype=torch.long))
        actual = p.view(8, 8).repeat_interleave(48, 0).repeat_interleave(48, 1).numpy()
        ok = label != 255
        ref = np.bincount(7 * label[ok] + actual[ok], minlength=49).reshape(7, 7)
        np.testing.assert_array_equal(ref, c[0])
        self.assertEqual(t.sum(), int((y.sum(-1) > 0).sum()))

    def test_union(self):
        self.assertEqual(miou(np.array([[1, 0, 0], [0, 2, 0], [0, 0, 0]])), 1.0)
        self.assertAlmostEqual(miou(np.array([[2, 1], [1, 0]])), 0.25)

    def test_ridge(self):
        x = {k: torch.randn(40, 5, 8) for k in ("L", "S")}
        y = torch.randint(100, 300, (40, 5, 7))
        y[:, 0] = 0
        ix = choose_indices(40, 11)
        state, info = fit(x, y, 0.01, 11, False)
        a = torch.cat([v[ix].flatten(0, 1) for v in x.values()]).double()
        a = torch.column_stack([a, torch.ones(len(a))])
        yy = y[ix].flatten(0, 1).repeat(2, 1).double()
        w = yy.sum(1) / 2304
        reg = torch.eye(9, dtype=torch.double) * (0.01 * w.sum())
        reg[-1, -1] = 0
        expected = torch.linalg.solve(a.T @ (a * w[:, None]) + reg, a.T @ yy / 2304)
        compare = logits(x["L"], state, "L")
        torch.testing.assert_close(compare[ix].flatten(0, 1), (a @ expected)[: len(a) // 2].float())
        self.assertEqual(info["images"], 68)


if __name__ == "__main__":
    unittest.main()
