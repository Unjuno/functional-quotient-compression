import unittest
import benchmark as b
import numpy as np


class Test(unittest.TestCase):
    def test_angles(self):
        self.assertLess(b.angle(np.eye(3), np.eye(3), np.eye(3)), 1e-6)

    def test_front(self):
        rows = [
            dict(mode=m, lsd=i, degrees=i, total100=i, us=i)
            for i, m in enumerate(b.modes)
        ]
        self.assertEqual(b.frontier(rows), ["mean"])

    def test_quant(self):
        x = np.random.default_rng(995).normal(size=(793, 3))
        x /= np.linalg.norm(x, axis=1)[:, None]
        j = b.d.anchors(x, 32)
        p = [x, np.zeros((793, 210)), np.eye(210)[:32]]
        c = b.pack("rank328", p, np.zeros((32, 210)), j)
        self.assertEqual(len(c), 1060)
        self.assertFalse(b.predict(p, c).any())
