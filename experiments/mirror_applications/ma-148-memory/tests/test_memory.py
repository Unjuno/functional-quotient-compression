from memory import *
import unittest


class Test(unittest.TestCase):
    def test_scores(self):
        g = np.random.default_rng(148000)
        b = g.normal(size=(1, 128, 64))
        q = g.normal(size=(4, 32, 64))
        u, v = g.normal(size=(2, 4, 32))
        np.testing.assert_allclose(
            scores("mirror", [b, u, v], q), scores("fused", [b, v - u], q), atol=1e-11
        )

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(148000, "private"))
        self.assertLess(r[-1]["recall"], r[0]["recall"])
