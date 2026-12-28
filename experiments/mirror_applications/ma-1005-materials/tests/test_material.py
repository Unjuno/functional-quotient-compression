import unittest
import material as m
import numpy as np


class Test(unittest.TestCase):
    def test_force(self):
        x = m.base("Cu")
        d = np.zeros_like(x)
        d[0, 1] = 1e-5
        _, f = m.radial(x, 1.12)
        np.testing.assert_allclose(
            f[0, 1],
            (m.radial(x - d, 1.12)[0] - m.radial(x + d, 1.12)[0]) / 2e-5,
            atol=1e-7,
        )
        np.testing.assert_allclose(f.sum(0), 0, atol=1e-12)

    def test_split(self):
        self.assertEqual(set(m.elements[3:]), {"Ni", "Pd", "Pt"})
        self.assertFalse(set(m.elements[:3]) & set(m.elements[3:]))

    def test_pack(self):
        a = np.ones((4, 3))
        for method in m.modes:
            b = m.pack(method, [("Cu", m.base("Cu"), a, a)])
            self.assertEqual(m.decode(b)[0], method)
