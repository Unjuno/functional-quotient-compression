import unittest
import numpy as np
import layout as l


class Test(unittest.TestCase):
    def test_layout(self):
        q = l.circuit(np.ones((2, 4)), True)
        for basis in ["cz", "cx"]:
            a = l.compile_one(q, l.graphs[0], basis, [0.01] * 3, 2, 1020)
            self.assertAlmostEqual(l.restore(a[-1]), l.obs(q, 0))

    def test_shift(self):
        a = np.ones((2, 4))

        def val(d):
            b = a.copy()
            b[0, 0] += d
            return l.obs(l.circuit(b, True), 0)

        self.assertAlmostEqual(
            (val(0.0001) - val(-0.0001)) / 0.0002,
            (val(np.pi / 2) - val(-np.pi / 2)) / 2,
        )

    def test_shape(self):
        self.assertEqual(len(l.graphs), 3)
        for g in l.graphs:
            self.assertEqual({i for p in g for i in p}, set(range(4)))
