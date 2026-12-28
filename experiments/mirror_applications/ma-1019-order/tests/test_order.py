import unittest
import order as o
import numpy as np


class Test(unittest.TestCase):
    def test_order(self):
        a, b = 0.7, 1.3
        self.assertGreater(np.linalg.norm(o.gate(a, b, 1) - o.gate(a, b, 0)), 0.2)
        np.testing.assert_allclose(
            o.gate(*o.fit(a, b, 0), 0), o.gate(a, b, 0), atol=1e-12
        )

    def test_coherent(self):
        x = np.random.default_rng(1019).normal(size=(8, 2))
        np.testing.assert_allclose(
            o.decode(o.pack("coherent", x)),
            o.decode(o.pack("independent", x)),
            atol=1e-12,
        )

    def test_observables(self):
        np.testing.assert_allclose(o.expects(np.eye(2)[None])[0, :3], np.eye(3))
