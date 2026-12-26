from unittest import TestCase, mock

import numpy as np
import torch
from clocks import proxy
from effects import condense, judge, panel, reverse, weights
from frozen import ALL, SENSORS, D
from readout import Probe


class Effects(TestCase):
    def test_metrics(self):
        cm = np.zeros((15, 3, 8, 60, 2, 2), np.int64)
        cm[..., 0, 0] = 100
        cm[..., 1, 1] = 100
        cm[0, ..., 0, 1] = 100
        events = np.arange(60) % 4
        w = weights(events)
        for i in range(4):
            self.assertTrue((w[:, events == i].sum(1) == 15).all())
        with mock.patch("frozen.allowed"):
            scores = condense(cm, events)
        self.assertEqual(set(scores), {"s1_known", "s1_held", "s2_known", "s2_held"})
        for x in scores.values():
            self.assertEqual(x["scores"]["native"]["miou"], 0.5)
            self.assertEqual(x["scores"]["native"]["macro_f1"], 2 / 3)
            self.assertEqual(x["vs"]["native"]["ci"], [0.5, 0.5])
            self.assertEqual(x["vs"]["native"]["omit"], [0.5] * 4)

    def test_pass_and_failure(self):
        z = {}
        for s in SENSORS:
            for r in [1, 2]:
                table = {k: {"miou": 0.69 if k != "view" else 0.71, "water_iou": 0.44} for k in ALL}
                comp = {k: {"delta": 0.02, "omit": [0.015] * 4, "ci": [0.01, 0.05]} for k in ALL}
                z[panel(s, r)] = {
                    "scores": table,
                    "simple": "direct",
                    "strong": "private",
                    "vs": comp,
                }
        rows = [
            {
                "sensor": s,
                "ratio": 4,
                "method": k,
                "head_bytes": 4 if k == "private" else 2,
                "total_bytes": 104 if k == "private" else 102,
                "full_ms": 30,
                "head_ms": 1,
            }
            for s in SENSORS
            for k in ALL
        ]
        test = {
            "gap_km": {"train": 145, "dev": 199},
            "media": {
                "test": {"event_counts": {k: {"0": 7540, "1": 1000, "-1": 100} for k in D["test"]}}
            },
        }

        def result():
            return judge(z, rows, test)["decision"]

        self.assertEqual(result(), "PASS")
        z["s1_held"]["vs"]["direct"]["ci"] = [-0.002, 0.03]
        self.assertEqual(result(), "PROMISING")
        z["s1_held"]["vs"]["direct"]["omit"] = [-0.02, 0.03, -0.02, 0.03]
        self.assertEqual(result(), "FAIL")
        z["s2_held"]["scores"]["native"]["miou"] = 0.49
        self.assertEqual(result(), "NOT ESTABLISHED")

    def test_inverse(self):
        x = torch.randn(1, 3, 3, 1536)
        model = Probe("direct", 10)
        with torch.no_grad():
            model.c.normal_(0, 0.03)
            a = reverse(model, x, "s2", 4)
            self.assertEqual(a["zero_columns"], 0)
            self.assertLess(a["max_inverse_logit_error"], 1e-12)
            model.weight[0, 0] = 0.0
            self.assertEqual(reverse(model, x, "s1", 2)["nonrepresentable_columns"], 1)

    def test_cost_and_fold(self):
        for s in SENSORS:
            free = proxy(s, "direct", 4)
            proposal = proxy(s, "view", 4)
            self.assertEqual(free, proxy(s, "folded", 4))
            self.assertEqual(free["head_mac"], 2 * proposal["head_mac"])
            self.assertLess(free["local_ops"], proposal["local_ops"])
            self.assertGreater(proposal["sampling_ops"], 0)
            self.assertEqual(proxy(s, "native", 1)["sampling_ops"], 0)
            self.assertEqual(proxy(s, "independent", 1)["head_mac"], 3 * proposal["head_mac"])
