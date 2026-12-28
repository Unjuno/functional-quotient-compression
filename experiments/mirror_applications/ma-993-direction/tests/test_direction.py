import unittest
import direction as d
import numpy as np


class Test(unittest.TestCase):
    def setUp(self):
        x = np.random.default_rng(993).normal(size=(793, 3))
        self.x = x / np.linalg.norm(x, axis=1)[:, None]

    def test_anchors(self):
        j = d.anchors(self.x, 32)
        self.assertEqual(len(set(j)), 32)
        self.assertEqual(j[:5], d.anchors(self.x, 5))

    def test_kernel(self):
        j = d.anchors(self.x, 32)
        self.assertGreater(
            np.linalg.eigvalsh(d.features("dense", self.x, j)[j]).min(), 0
        )

    def test_zero(self):
        j = d.anchors(self.x, 5)
        a = np.zeros((793, 210), "f")
        p = [self.x, a, np.eye(210)[:16]]
        c = d.code("mirror", p, a[j], j)
        self.assertEqual(len(c), 352)
        np.testing.assert_equal(d.predict(p, c), a)
