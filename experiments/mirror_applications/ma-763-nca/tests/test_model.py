import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_split(self):
        self.assertEqual(b.seen.sum(), 48)

    def test_blind(self):
        t = b.rand(64, 4).exp()
        z = b.fit(t, "mirror")
        t[~b.seen] *= 5
        torch.testing.assert_close(z, b.fit(t, "mirror"))

    def test_product(self):
        t = (b.rand(8, 4)[b.i] + b.rand(8, 4)[b.j]).exp()
        torch.testing.assert_close(
            b.decode(*b.fit(t, "mirror"), "mirror"), t, rtol=1e-5, atol=1e-5
        )
