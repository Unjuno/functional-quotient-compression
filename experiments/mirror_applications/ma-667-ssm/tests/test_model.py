import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_estimate(self):
        t = torch.full((24, 32), -4.0)
        torch.testing.assert_close(b.estimate(b.trace(t.double(), 256)), t)

    def test_rank(self):
        t = b.rand(24, 2) @ b.rand(2, 32)
        torch.testing.assert_close(b.decode(b.load(b.pack(*b.encode(t, "mirror")))), t)

    def test_truncate(self):
        self.assertEqual(
            b.generate([torch.zeros(24, 32)], "truncate")[:, 256:].abs().sum(), 0
        )
