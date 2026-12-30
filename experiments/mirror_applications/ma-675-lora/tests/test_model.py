import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_vote(self):
        x = torch.tensor([[[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0]]])
        torch.testing.assert_close(b.ties(x), x[:, 0])

    def test_cancel(self):
        self.assertEqual(
            b.ties(torch.tensor([[[1.0, 0.0], [-1.0, 0.0]]])).abs().sum(), 0
        )

    def test_apply(self):
        x, a, z, v = b.rand(2, 4, 8), b.rand(8, 3), b.rand(2, 3), b.rand(3, 8)
        torch.testing.assert_close(
            b.apply(x, b.load(b.pack(a, v, z))), x @ ((a * z[:, None]) @ v)
        )
