from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "source"))
from model import MMoE, METHODS, payload, restore
from events import START_DEV, START_AUDIT, partition, encode


class Mechanism(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.x = torch.tensor([[991, 4095, 14, 23, 23], [4, 1, 0, 0, 0], [2, 1, 0, 5, 0]])

    def test_native_follows_gated_expert_equation(self):
        m = MMoE("native")
        z = m.encoder(self.x)
        experts = torch.stack([F.relu(F.linear(z, w, b)) for w, b in
                               zip(m.experts.weight.chunk(6), m.experts.bias.chunk(6))], 1)
        preds = []
        for gate, tower in zip(m.gates, m.towers):
            routing = gate(z).softmax(-1)
            preds.append(tower((routing[:, :, None] * experts).sum(1)))
        torch.testing.assert_close(m(self.x), torch.cat(preds, dim=1))

    def test_paired_initialization_and_roundtrip(self):
        torch.manual_seed(1070)
        ref = MMoE("native")(self.x)
        for method in METHODS:
            torch.manual_seed(1070)
            m = MMoE(method)
            output = m(self.x)
            if method != "uniform":
                torch.testing.assert_close(output, ref, atol=1e-7, rtol=1e-6)
            output.sum().backward()
            self.assertTrue(all(p.grad is not None for p in m.parameters()))
            if hasattr(m, "code"):
                self.assertGreater(m.code.grad.norm().item(), 0)
            buf = payload(m)
            replay = restore(buf)
            self.assertEqual(payload(replay), buf)
            self.assertTrue(torch.equal(output, replay(self.x)))
            with self.assertRaises(ValueError):
                restore(buf + b"x")

    def test_rotation_and_routing(self):
        m = MMoE("mirror")
        with torch.no_grad():
            m.code[0].fill_(0.7)
        h = torch.randn(11, 6, 32)
        rotated = m.task_view(h, 0, "normal")
        torch.testing.assert_close(h.norm(dim=-1), rotated.norm(dim=-1))
        self.assertTrue(torch.equal(m.task_view(h, 1, "swap"), rotated))
        y, gates = m(self.x, return_gate=True)
        ablated, plain = m(self.x, "zero", True)
        self.assertTrue(torch.equal(gates, plain))
        self.assertFalse(torch.equal(y[:, 0], ablated[:, 0]))
        self.assertTrue(torch.equal(y[:, 1], ablated[:, 1]))

    def test_time_and_no_post_display_features(self):
        frame = pd.DataFrame(dict(time_ms=[START_DEV-1, START_DEV, START_AUDIT, START_AUDIT+1],
                                  user_id=3, video_id=6, tab=2, duration_ms=600,
                                  hourmin=900, is_click=[0, 1, 1, 0], is_like=[0, 0, 1, 0],
                                  is_rand=[0, 0, 0, 1]))
        for index, stage in enumerate(("train", "dev", "audit")):
            self.assertEqual(list(partition(frame, stage).index), [index])
        a = encode(frame)
        frame["is_like"] = 1 - frame.is_like
        frame["is_click"] = 1 - frame.is_click
        self.assertTrue(torch.equal(a.x, encode(frame).x))
        self.assertTrue(np.all(a.x[0].numpy() == [3, 6, 2, 9, 9]))
