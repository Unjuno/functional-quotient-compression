from bench import *
import unittest


class Test(unittest.TestCase):
    x = np.random.default_rng(1).normal(size=(256, 16))
    s = np.arange(256) % 4 != 0

    def test_dense(self):
        np.testing.assert_allclose(
            decode(pack("dense", np.eye(16), self.x, self.s), np.zeros((1, 16)))[:, 0],
            np.tanh(self.x),
            atol=1e-6,
        )

    def test_nibbles(self):
        self.assertEqual(len(pack("mirror", np.eye(16), self.x, self.s)), 2432)

    def test_no_leak(self):
        y = self.x.copy()
        y[~self.s] += 1
        for m in ["mirror", "residual"]:
            self.assertEqual(
                pack(m, np.eye(16), y, self.s)[:-256],
                pack(m, np.eye(16), self.x, self.s)[:-256],
            )
