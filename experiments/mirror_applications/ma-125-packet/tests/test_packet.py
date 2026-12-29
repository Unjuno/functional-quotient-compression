from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_aligned(self):
        p, t = teacher(125000, "aligned")
        np.testing.assert_equal(
            propose(*load(export("mirror", p, t)), idx[:, 0]), top(p, t)
        )

    def test_private(self):
        r = list(run(125000, "private"))
        self.assertLess(r[-1]["hit"], r[2]["hit"])

    def test_marginals(self):
        p, t = teacher(125000, "private")
        q = np.empty_like(p)
        q[idx, t] = p
        np.testing.assert_equal(top(p, t)[:, :, 1], np.argsort(-q)[:, :2])
