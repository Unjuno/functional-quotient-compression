import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_js(self):
        self.assertAlmostEqual(b.js(torch.eye(2)[:, None]), 0.693147, places=5)

    def test_reconstruct(self):
        torch.manual_seed(726000)
        t = b.rand(12, 3) @ b.rand(3, 1920)
        torch.testing.assert_close(
            b.decode(b.load(b.pack(*b.encode(t, "mirror")))), t, atol=2e-5, rtol=1e-5
        )

    def test_private(self):
        p = [b.rand(12, 24, 24), b.rand(1, 1920)]
        x = b.rand(8, 64)
        y = b.predict(p, x)
        p[0][0].zero_()
        torch.testing.assert_close(y[1:], b.predict(p, x)[1:])
