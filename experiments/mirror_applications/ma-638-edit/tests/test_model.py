import unittest, bench, numpy as np


class Tests(unittest.TestCase):
    def test_nonlinear(self):
        x = np.ones((2, 8))
        np.testing.assert_array_equal(bench.phi(x * 2), 4 * bench.phi(x))

    def test_collision(self):
        p = dict(keys=np.eye(8), radii=np.full(8, 0.08))
        j, a = bench.lookup(p, np.eye(8))
        np.testing.assert_array_equal(j, np.arange(8))
        self.assertTrue(a.all())

    def test_private(self):
        p = dict(
            schema=np.frombuffer(b"mirror", "u1"),
            keys=np.eye(8),
            relation=np.zeros((4, 16)),
            exceptions=np.array([3]),
            private=np.ones((1, 16)),
        )
        out = bench.decode(p, np.arange(8), np.ones(8, dtype=bool))
        self.assertEqual(out.sum(), 16)
