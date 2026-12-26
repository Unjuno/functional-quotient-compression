"""Synthetic fixtures only, including before the fresh split opens."""

from unittest import TestCase, mock

import numpy as np
import torch
from clockwork import bench, calculations
from contract import SEEDS, TAGS, VIEWS
from encode import cells
from evaluation import GROUPS, bootstrap, judge, latency, metrics, panel
from fitting import train_model


class Protocol(TestCase):
    def test_panel_coverage(self):
        with mock.patch("encode.allowed"):
            groups = [panel(*c) for c in cells("test")]
        self.assertEqual([groups.count(g) for g in GROUPS], [4, 4, 2, 2])
        self.assertEqual(cells("train"), [("s1", 1), ("s1", 3), ("s2", 1), ("s2", 3)])

    def test_bootstrap_strata(self):
        regions = np.arange(64) % 2
        w = bootstrap(regions)
        self.assertEqual(w.shape, (2000, 64))
        for i in (0, 1):
            self.assertTrue((w[:, regions == i].sum(1) == 32).all())
        np.testing.assert_array_equal(w, bootstrap(regions))

    def test_metrics_analytic(self):
        cm = np.zeros((len(VIEWS), len(SEEDS), 12, 64, 5, 5), dtype=np.int64)
        cm[..., 0, 0] = 2
        cm[..., 1, 1] = 2
        cm[VIEWS.index("native"), :, :, 0:32, 0, 1] = 2
        regions = np.arange(64) // 32
        with mock.patch("encode.allowed"):
            obs = metrics(cm, regions)
        for k in GROUPS:
            self.assertAlmostEqual(obs[k]["scores"]["native"], 2 / 3)
            self.assertAlmostEqual(obs[k]["macro_f1"]["native"], 0.8)
            np.testing.assert_allclose(obs[k]["view_minus"]["native"]["ci"], [1 / 3, 1 / 3])

    def test_thresholds(self):
        facts = {"ids": list(range(64)), "counts": [32, 32], "class_counts": [3000] * 5}
        stats = {}
        for k in GROUPS:
            vals = {t: 0.35 if t == "view" else 0.30 for t in VIEWS}
            stats[k] = {
                "scores": vals,
                "simple": "gate",
                "strong": "free",
                "view_minus": {t: {"delta": 0.05, "ci": [0.01, 0.09]} for t in VIEWS},
            }
        rows = [
            {
                "sensor": s,
                "ratio": 4,
                "method": t,
                "head_bytes": 3 if t == "private" else 1,
                "total_bytes": 103 if t == "private" else 101,
                "head_ms": 2,
                "batch_ms": 100,
            }
            for s in ["s1", "s2", "spot"]
            for t in VIEWS
        ]

        def result():
            return judge(stats, facts, rows)["decision"]

        self.assertEqual(result(), "PASS")
        stats["GSD"]["view_minus"]["native"]["ci"] = [-0.01, 0.05]
        self.assertEqual(result(), "PROMISING")
        stats["BOTH"]["scores"]["native"] = 0.1
        self.assertEqual(result(), "NOT ESTABLISHED")
        stats["GSD"]["view_minus"]["swap"]["delta"] = 0.001
        self.assertEqual(result(), "FAIL")
        stats["KNOWN"]["scores"]["native"] = 0.1
        self.assertEqual(result(), "NOT ESTABLISHED")

    def test_compute(self):
        view = calculations("s1", "view", 4)
        gate = calculations("s1", "gate", 4)
        self.assertEqual(view["total_mac"], gate["total_mac"])
        self.assertGreater(view["local_ops"], gate["local_ops"])
        self.assertEqual(view["decoder_mac"], 576 * 1536 * 5)
        self.assertEqual(2 * view["decoder_mac"], calculations("s1", "free", 3)["decoder_mac"])
        self.assertEqual(0, calculations("s2", "gate", 1)["sampling_ops"])
        self.assertLess(calculations("spot", "view", 4)["projection_mac"], view["projection_mac"])

    def test_warmups(self):
        names = ["native", "view", "free"]
        trace = []
        b = bench(names, trace.append, 3, 7)
        for name in names:
            self.assertEqual(trace.count(name), 10)
            self.assertEqual(len(b[name]["ns"]), 7)
            self.assertGreaterEqual(b[name]["p95"], b[name]["ms"])
        doc = {"sensors": {"s2": {"head": {"4": b}, "full": b}}}
        self.assertEqual(latency(doc, "free", "s2", 3)["batch_ms"], "")
        self.assertEqual(latency(doc, "free", "s2", 4)["batch_ms"], b["free"]["ms"])

    def test_training_scratch_and_replay(self):
        from heads import highpass

        rng = torch.Generator().manual_seed(8)
        data = {key: torch.randn((6, 4, 4, 1536), generator=rng) for key in cells("train")}
        y = torch.randint(-1, 5, (6, 4, 4), generator=rng)
        detail = {key: highpass(x) for key, x in data.items()}
        traces = set()
        for tag in TAGS:
            a, r = train_model(tag, 99, (y, data, detail), 2)
            b, p = train_model(tag, 99, (y, data, detail), 2)
            self.assertEqual(r["loss_history"], p["loss_history"])
            traces.add(r["order"])
            for name, theta in a.state_dict().items():
                self.assertTrue(torch.equal(theta, b.state_dict()[name]))
            for key, x in data.items():
                self.assertTrue(torch.equal(a(x, *key), a(x, *key, residual=detail[key])))
        self.assertEqual(len(traces), 1)
