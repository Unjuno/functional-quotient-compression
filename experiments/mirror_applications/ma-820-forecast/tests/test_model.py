import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_holdout(self):
        self.assertEqual((~b.seen).sum(), 48)
        v = b.rand(192, 8).exp()
        p = b.fit(v, "mirror")
        v[~b.seen] += 10
        torch.testing.assert_close(p, b.fit(v, "mirror"))

    def test_factor(self):
        v = (0.2 * b.rand(16, 8)[b.i] + 0.2 * b.rand(12, 8)[b.j]).exp()
        torch.testing.assert_close(b.equilibrium(b.fit(v, "mirror"), "mirror"), v)

    def test_fixed(self):
        t = b.rand(192, 8)
        out = b.forecast([torch.tensor([0.75]), t], "full", t[:, None])
        torch.testing.assert_close(out[2], t[:, None])
