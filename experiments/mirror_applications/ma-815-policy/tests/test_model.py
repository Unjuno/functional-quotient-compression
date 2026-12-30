import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_dynamics(self):
        d = b.rand(16, 16, 16) / 8
        x = b.rand(16, 128, 16)
        torch.testing.assert_close(b.run_policy([d], "full", x, d), x / 256)

    def test_append(self):
        a = b.rand(16, 4)
        w = b.rand(4, 256)
        self.assertEqual(len(b.pack(a, w)) - len(b.pack(a[:-1], w)), 16)

    def test_fit(self):
        x = b.rand(16, 64, 16)
        a = b.rand(16, 16, 16)
        torch.testing.assert_close(
            b.fit(None, x, x @ a, "full")[0], a, atol=1e-5, rtol=1e-5
        )
