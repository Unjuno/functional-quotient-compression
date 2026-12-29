from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_rank(self):
        g = np.random.default_rng(138000)
        p = softmax(
            g.normal(size=(64, 1, 16)) + g.normal(size=(4, 1)) * g.normal(size=(1, 16)),
            -1,
        ).astype("f")
        for m in ("mirror", "bias"):
            np.testing.assert_allclose(reconstruct(*load(export(m, p))), p, atol=1e-6)

    def test_entropy(self):
        self.assertAlmostEqual(
            -np.log(joint(np.ones((4, 16)), inc)).mean(), 4 * np.log(16)
        )

    def test_tied(self):
        p = np.ones((64, 4, 16), "f") / 16
        np.testing.assert_allclose(reconstruct(*load(export("tied", p))), p)
