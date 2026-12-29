from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        self.k = t.nn.functional.normalize(t.randn(32, 16))
        self.q = t.randn(10, 16)

    def state(self, m):
        return load(pack(m, self.k, t.randn(32, 8), t.randn(8, 4), 0.25))

    def test_posterior(self):
        _, p = forward(t.ones(10, 8), self.q, *self.state("posterior"))
        t.testing.assert_close(
            p, (-8 * t.cdist(self.q, self.k).square()).softmax(1), atol=2e-5, rtol=1e-4
        )

    def test_recurrence(self):
        _, p = forward(t.ones(10, 8), self.q, *self.state("mirror"))
        t.testing.assert_close(
            p,
            (((self.q @ self.k.T * 12).softmax(1) @ self.k) @ self.k.T * 12).softmax(1),
        )

    def test_size(self):
        self.assertEqual(
            len(pack("mirror", self.k, t.randn(32, 8), t.randn(8, 4), 0.25)), 3328
        )
