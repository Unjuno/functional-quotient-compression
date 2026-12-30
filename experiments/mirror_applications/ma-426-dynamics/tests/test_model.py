from bench import *
import unittest


class Test(unittest.TestCase):
    def test_solver(self):
        np.testing.assert_allclose(
            decode(pack("table", [0.25, 4], [np.ones((16, 12))])),
            np.exp(0.25j),
            atol=1e-7,
        )

    def test_missing(self):
        s = np.indices((16, 12)).sum(0) % 4 != 0
        for m in ["mirror", "task", "table", "als", "additive"]:
            for a, b in zip(
                fit(m, np.ones(s.shape), s), fit(m, np.where(s, 1.0, 99.0), s)
            ):
                np.testing.assert_array_equal(a, b)

    def test_product(self):
        y = np.arange(1, 17)[:, None] * np.arange(1, 13)
        a, b = fit("mirror", y, np.indices(y.shape).sum(0) % 4 != 0)
        np.testing.assert_allclose(a * b, y)
