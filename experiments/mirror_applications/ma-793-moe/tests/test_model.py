import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_fuse(self):
        p = b.load(b.encode(b.rand(16, 1024), b.rand(32, 16), "mirror"))
        x = b.rand(64, 32)
        torch.testing.assert_close(
            b.predict(x, p, "mirror")[0],
            b.predict(x, p, "fused")[0],
            atol=2e-5,
            rtol=1e-5,
        )

    def test_drop(self):
        p = b.load(b.encode(b.rand(16, 1024), b.rand(32, 16), "mirror"))
        self.assertEqual(b.predict(b.rand(8, 32), p, "mirror", 3)[1][:, 3].sum(), 0)

    def test_zero(self):
        p = b.load(b.encode(b.rand(16, 1024), torch.zeros(32, 16), "mirror"))
        self.assertEqual(b.predict(b.rand(8, 32), p, "mirror")[0].norm(), 0)
