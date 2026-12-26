from unittest import TestCase, mock

import numpy as np
import torch
from contract import ALL, RATIOS, SEEDS, VIEWS, sha
from evaluation import metrics, panel
from heads import ALT, Head, highpass
from independent import confusions, detail, direct, grouped, intervals, summarize
from reproduce import same
from score import counts
from score import summarize as first


class ReplayTests(TestCase):
    def test_new_eval_path(self):
        torch.manual_seed(42)
        a = torch.randn(4, 8, 8, 1536)
        b = detail(a)
        self.assertTrue(torch.equal(b, highpass(a)))
        for policy in VIEWS:
            net = Head(ALT.get(policy, policy), 111).eval()
            with torch.no_grad():
                for v in net.parameters():
                    v.normal_(0, 0.1)
                for sensor in ALL:
                    for ratio in RATIOS:
                        self.assertEqual(grouped(sensor, ratio), panel(sensor, ratio))
                        new = direct(net.state_dict(), policy, sensor, ratio, a, b)
                        prev = net(a, sensor, ratio, policy)
                        self.assertTrue(torch.equal(new, prev), (policy, sensor, ratio))
                        self.assertEqual(sha(new.numpy().tobytes()), sha(prev.numpy().tobytes()))

    def test_counts_and_summaries(self):
        g = np.random.default_rng(991)
        y = g.integers(-1, 5, size=(12, 24, 24))
        p = g.integers(0, 5, size=y.shape)
        y[3] = -1
        cm = confusions(y, p)
        np.testing.assert_array_equal(cm, counts(torch.from_numpy(p), torch.from_numpy(y)))
        for ref, alt in zip(first(cm), summarize(cm), strict=True):
            np.testing.assert_array_equal(ref, alt)
        self.assertEqual(summarize(cm[3])[0], 0)
        self.assertEqual(cm.sum(), int((y >= 0).sum()))

    def test_strata_and_independent_quantiles(self):
        g = np.random.default_rng(43)
        cm = g.integers(0, 12, (len(VIEWS), len(SEEDS), 12, 64, 5, 5))
        areas = g.permutation(np.repeat([0, 1], 32))
        with mock.patch("encode.allowed"):
            ref = metrics(cm, areas)
            v = intervals(cm, areas, ref)
        self.assertEqual(v["paired_intervals"], 48)
        self.assertLess(v["max_error"], 1e-12)

    def test_ignored_times_only(self):
        a = {"reference": {"wall_s": 1.5, "seed": 333}, "records": {"loss_history": [0.12]}}
        b = {"reference": {"wall_s": 9.1, "seed": 333}, "records": {"loss_history": [0.12]}}
        same(a, b)
        b["records"]["loss_history"] = [0.121]
        with self.assertRaises(AssertionError):
            same(a, b)
