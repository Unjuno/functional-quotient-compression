from memory import *
import unittest


class Test(unittest.TestCase):
    def test_scores(self):
        g = np.random.default_rng(149000)
        b = g.normal(size=(128, 64))
        q = g.normal(size=(6, 32, 64))
        v = np.packbits(g.random((4, 64)) > 0.5, axis=1)
        np.testing.assert_allclose(
            scores("mirror", [b, v], q), scores("fused", [b, v], q), atol=1e-11
        )

    def test_walsh(self):
        s = signs("walsh", np.arange(6))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(6))

    def test_private(self):
        r = list(run(149000, "private"))
        self.assertLess(r[-1]["recall"], r[0]["recall"])
