from memory import *
import unittest


class Test(unittest.TestCase):
    def test_equivalence(self):
        g = np.random.default_rng(143000)
        a = [g.normal(size=(128, 64)), g.normal(size=(4, 64))]
        q = g.normal(size=(768, 64))
        np.testing.assert_equal(retrieve("factor", a, q), retrieve("mirror", a, q))

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(143000, "private"))
        self.assertLess(r[-1]["recall"], r[0]["recall"])
