from unittest import TestCase, mock

import numpy as np
import torch
from check_flood import alt_metric, independent_state, intervals
from effects import condense
from frozen import ALL, ALT
from heads import highpass
from readout import Probe, fold
from water import stats


class Independent(TestCase):
    def test_program(self):
        x = torch.randn(2, 3, 3, 1536)
        dx = highpass(x)
        for k in ALL:
            net = Probe(ALT.get(k, k), 5)
            with torch.no_grad():
                for t in net.parameters():
                    t.normal_(0, 0.01)
            if k == "folded":
                net = fold(net)
            for s in ["s1", "s2"]:
                for r in [1, 2, 3, 4]:
                    expected = net(x, s, r, k)
                    actual = independent_state(net.state_dict(), k, s, r, x, dx)
                    self.assertTrue(torch.equal(expected, actual), (k, s, r))

    def test_statistics(self):
        rng = np.random.default_rng(341)
        x = rng.integers(0, 150, (15, 3, 8, 60, 2, 2))
        geo = rng.permutation(np.arange(60) % 4)
        for a, b in zip(alt_metric(x), stats(x), strict=True):
            np.testing.assert_allclose(a, b, atol=1e-13)
        with mock.patch("frozen.allowed"):
            res = intervals(x, geo, condense(x, geo))
        self.assertEqual(res["intervals"], 56)
        self.assertEqual(res["omission_contrasts"], 224)
