import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_edge(self):
        j, k = b.layout()
        self.assertTrue((j != k).any() and (j == k).any())

    def test_apply(self):
        x = b.rand(8, 16)
        torch.testing.assert_close(
            b.apply(x, torch.eye(16).repeat(1, 2)), x.repeat(1, 2)
        )

    def test_rank(self):
        t = b.rand(12, 3) @ b.rand(3, 512)
        u, z, v = b.load(b.pack(*b.encode(t, "mirror")))
        torch.testing.assert_close(u + z @ v, t, atol=3e-5, rtol=1e-5)
