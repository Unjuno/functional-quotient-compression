import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

import study
from study import SEEDS, split, SENSORS, NAMES, read
from physical import panel, stem_id, feature_id, physical, distinct
from decoders import choose, fit, predict, design, save_head, REDIRECT
from readout import fit as older
from eval_ch import judge, paired
from clocks_ch import cost


class Split(unittest.TestCase):
    def test_no_cross_scene(self):
        parts = split()
        self.assertEqual([len({r[1] for r in g}) for g in parts.values()], [10, 2, 8])
        self.assertEqual(len({r[0] for g in parts.values() for r in g}), 630)
        self.assertEqual(len({r[1] for g in parts.values() for r in g}), 20)

    def test_closed(self):
        with patch.object(study, "OPEN", Path("missing.json")):
            with self.assertRaises(RuntimeError):
                panel("audit", "fit")
        for label, context in [("unused", "fit"), ("train", "test")]:
            with self.assertRaises(ValueError):
                panel(label, context)

    def test_same_scenes_per_half(self):
        for seed in SEEDS:
            ids, a = choose(311, seed)
            self.assertEqual(len(set(ids.tolist())), 264)
            self.assertEqual(int(a.sum()), 132)
            x = {"L": torch.arange(311), "S": 1000 + torch.arange(311)}
            u = design(x, x["L"], seed, "half_mix")[0]["shared"]
            v = design(x, x["L"], seed, "half_flip")[0]["shared"]
            torch.testing.assert_close((u[0] + v[0] - 1000) // 2, ids)
            torch.testing.assert_close(u[1], v[1])
            self.assertTrue(((u[0] - v[0]).abs() == 1000).all())


class Policies(unittest.TestCase):
    def test_equivalent_fit(self):
        x = {k: torch.randn(61, 13, 7) for k in SENSORS}
        y = torch.randint(0, 98, (61, 13, 7))
        y[0:18, :4] = 0
        for tag in ["private", "shared"]:
            a, info = fit(x, y, 108101, tag)
            b, _ = older(x, y, 0.001, 108101, tag == "private")
            for k, v in a.items():
                torch.testing.assert_close(v, b[k], atol=1.0e-6, rtol=0)
            self.assertEqual(sum(info["images"].values()), 2 * int(61 * 0.85))

    def test_role_routes(self):
        x = torch.ones(2, 3, 4)
        params = {k + ".w": torch.full((7, 4), float(v)) for k, v in zip("LS", [1, 2])}
        params.update({k + ".b": torch.zeros(7) for k in "LS"})
        with TemporaryDirectory() as folder:
            path = Path(folder) / "route.st"
            for tag, value in [("mean", 6), ("private", 4), ("by_role", 8)]:
                save_head(path, params, tag)
                head = read(path)
                self.assertEqual(float(predict(x, head, "L", "test").mean()), value)
                self.assertEqual(float(predict(x, head, "S", "test").mean()), 12 - value)
                self.assertEqual(float(predict(x, head, "L", "fit").mean()), 6 if tag == "mean" else 4)

    def test_interventions(self):
        self.assertEqual(stem_id("constant_S", "L"), "reverse")
        self.assertEqual(stem_id("constant_S", "S"), "mirror")
        self.assertEqual(physical("constant_S"), "mirror")
        self.assertEqual(physical("inverse_fixed"), "mirror")
        self.assertEqual(physical("zero_fixed"), "rank8")
        self.assertNotIn("constant_S", REDIRECT)
        self.assertEqual(REDIRECT["constant_fixed"], "rotate")
        for s in SENSORS:
            for k in NAMES:
                self.assertIn(feature_id(k, s), distinct(s, "audit"))
                if k not in REDIRECT:
                    self.assertIn(feature_id(k, s), distinct(s, "train"))
        c = cost("mean", "S")
        self.assertEqual(c["head_mac_per_image"], 2 * cost("private", "S")["head_mac_per_image"])
        self.assertEqual(c["batch4_mac"] - cost("private", "S")["batch4_mac"], 4 * 64 * 768 * 7)

    def test_storage(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tmp.st"
            params = {"shared.w": torch.ones(7, 768), "shared.b": torch.zeros(7)}
            p = {k + s[6:]: v for k in "LS" for s, v in params.items()}
            r = save_head(path, params, "half_mix")
            pr = save_head(path, p, "private")
            self.assertLess(r["bytes"], pr["bytes"])
            self.assertEqual(pr["bytes"], path.stat().st_size)


class Gate(unittest.TestCase):
    def example(self):
        m, r = {}, []
        for ctx in ["fit", "test"]:
            for s in SENSORS:
                key = ctx + "-" + s
                m[key] = {}
                for k in NAMES:
                    cm = np.eye(7, dtype=np.int64) * 100 + 25
                    if k in ("shared", "half_mix", "half_flip", "rotate"):
                        cm += 30 * np.eye(7, dtype=np.int64)
                    m[key][k] = {str(i): {"scene": [cm.tolist()] * 8} for i in SEEDS}
                    r.append(
                        dict(
                            panel=key,
                            method=k,
                            batch_median_ms=1000,
                            bytes=100 if k == "private" else 40 if k == "rotate" else 79,
                        )
                    )
        ev = {"test": {"facts": dict(tiles=193, valid_per_scene=[29] * 8, class_support=[12] * 7)}}
        return paired(m), ev, r

    def test_contrasts(self):
        metrics, events, rows = self.example()
        a = judge(metrics, events, rows)
        self.assertEqual(a["decision"], "PASS")
        self.assertEqual(a["sensor_rotation"], "PASS")
        self.assertEqual(a["constant_orientation"], "FAIL")
        metrics["test-L"]["contrasts"]["limited-private"]["ci"] = [-0.01, 0.02]
        self.assertEqual(judge(metrics, events, rows)["decision"], "PROMISING")
        metrics["test-L"]["mean"]["half_flip"] = 0.1
        self.assertEqual(judge(metrics, events, rows)["decision"], "FAIL")
        self.assertEqual(judge(metrics, events, rows)["sensor_rotation"], "PASS")
        events["test"]["facts"]["valid_per_scene"] = [1, 2, 3]
        self.assertEqual(judge(metrics, events, rows)["decision"], "NOT ESTABLISHED")

    def test_unequal_scene_bootstrap(self):
        from assess import bootstrap
        from readout import miou

        rng = np.random.default_rng(108101)
        a = rng.integers(0, 315, (5, 8, 7, 7))
        draws = rng.integers(0, 8, (127, 8))
        true = [miou(a[:, r].sum(1)).mean() for r in draws]
        np.testing.assert_allclose(bootstrap(a, draws), true, atol=1.0e-14, rtol=0)


if __name__ == "__main__":
    unittest.main()
