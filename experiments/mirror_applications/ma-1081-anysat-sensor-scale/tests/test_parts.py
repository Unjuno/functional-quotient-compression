from unittest import TestCase

import torch
from diagnostics import boundary, responses, updated
from heads import Head, highpass


class Parts(TestCase):
    def test_spatial_support(self):
        x = (
            torch.arange(36)
            .reshape(1, 6, 6, 1)
            .float()
            .repeat_interleave(4, dim=1)
            .repeat_interleave(4, dim=2)
        )
        mask = boundary()
        self.assertEqual(int(mask.sum()), 380)
        detail = highpass(x)
        self.assertTrue((detail[:, ~mask] == 0).all())
        self.assertTrue((detail[:, mask] != 0).all())

    def test_linear_rewrite(self):
        torch.manual_seed(11)
        x = torch.randn(1, 5, 5, 1536)
        dx = highpass(x)
        for k in ["spatial", "view"]:
            head = Head(k, 11)
            with torch.no_grad():
                head.gain.normal_()
                head.bias.normal_()
            for s in ["s1", "s2", "spot"]:
                for r in range(1, 5):
                    a, b = responses(head.state_dict(), x, dx, s, r, k)
                    self.assertTrue(torch.equal(a["both"], head(x, s, r)))
                    torch.testing.assert_close(a["both"], b, atol=3e-6, rtol=1e-5)
                    torch.testing.assert_close(
                        a["both"], a["patch"] + a["subpatch"] - a["neither"], atol=3e-6, rtol=1e-5
                    )

    def test_corrections(self):
        import numpy as np

        a = updated(
            np.array([1, 0, 3, -1, 0]), np.array([2, 0, 1, 1, 2]), np.array([1, 2, 2, 0, 0])
        )
        self.assertEqual(
            a, {"valid": 4, "changed": 4, "corrected": 2, "damaged": 1, "net_correct": 1}
        )
