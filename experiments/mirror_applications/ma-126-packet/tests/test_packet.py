from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_aligned(self):
        p, t = teacher(126000, "aligned")
        np.testing.assert_equal(
            propose(*load(export("mirror", p, t)), idx[:, 0]), top(p, t)
        )

    def test_private(self):
        r = list(run(126000, "private"))
        self.assertLess(r[-1]["hit"], r[2]["hit"])

    def test_cartesian(self):
        p, t = teacher(126000, "aligned")
        d, v, s = beam(*load(export("mtp", p, t)), idx[:, 0])
        np.testing.assert_equal(v.sum(1), 2)
        np.testing.assert_allclose(s.sum(1), np.sort(p)[:, -2:].sum(1))
