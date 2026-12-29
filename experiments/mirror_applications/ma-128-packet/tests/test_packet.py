from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_central(self):
        p, t, _ = teacher(128000, "aligned")

        def result(m):
            return draw(
                *load(export(m, p, t)),
                np.random.default_rng(1),
                np.random.default_rng(2),
            )[0]

        np.testing.assert_equal(result("mirror"), result("strat"))

    def test_repeat(self):
        p, t, _ = teacher(128000, "private")
        self.assertFalse(
            draw("repeat", [p, t], np.random.default_rng(1), None)[1].any()
        )

    def test_prob(self):
        p, t, y = teacher(128000, "private")
        np.testing.assert_allclose(p.sum(1), 1, atol=1e-6)
        self.assertTrue(((p * (t == y[:, None])).sum(1) > 0.5).all())
