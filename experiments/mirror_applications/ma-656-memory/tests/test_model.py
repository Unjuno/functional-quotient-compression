import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_exact(self):
        k = b.rand(2, 16, 16)
        q = b.rand(256, 32)
        torch.testing.assert_close(b.route(k, q), b.route(b.flat(k), q))

    def test_reconstruct(self):
        t = b.rand(256, 8) @ b.rand(8, 256)
        _, z, d = b.load(b.pack(*b.encode(b.rand(2, 16, 16), t, "mirror")))
        torch.testing.assert_close(z @ d, t, atol=3e-5, rtol=1e-5)

    def test_add(self):
        t = (b.rand(16, 1, 256) + b.rand(1, 16, 256)).flatten(0, 1)
        _, u, v = b.encode(None, t, "add")
        torch.testing.assert_close((u[:, None] + v).flatten(0, 1), t)
