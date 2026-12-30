import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_rank(self):
        t = (b.rand(24, 4) @ b.rand(4, 512)).view(24, 16, 32)
        torch.testing.assert_close(
            t, b.decode(b.load(b.pack(*b.encode(t, "mirror")))), atol=1e-5, rtol=1e-5
        )

    def test_causal(self):
        w, s = b.stream(torch.zeros(24, 16, 32))
        self.assertEqual(s[0][1].sum(), 0)
        self.assertAlmostEqual(float(s[16][1][0].sum()), 0.2)

    def test_transfer(self):
        t = b.rand(24, 16, 32)
        q = b.encode(t, "mirror")
        t[18:] += 5
        torch.testing.assert_close(q[:2], b.encode(t, "mirror")[:2])
