import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_rank(self):
        t = b.rand(24, 4) @ b.rand(4, 512)
        torch.testing.assert_close(
            b.decode(b.load(b.pack(*b.encode(t, "mirror")))), t, atol=3e-5, rtol=1e-5
        )

    def test_gain(self):
        t = b.rand(1, 512).repeat(24, 1)
        torch.testing.assert_close(b.decode(b.encode(t, "gain")), t)

    def test_constant(self):
        x = torch.ones(8, 16)
        i = torch.zeros(8, 8, dtype=torch.long)
        y, _, _, s = b.graph([torch.eye(16), b.rand(1, 512)], x, i, i)
        self.assertEqual(s[-1], 0)
