from bench import *
import unittest


class Test(unittest.TestCase):
    s = np.indices((8, 16)).sum(0) % 4 != 0

    def test_holdout(self):
        for m in ["token", "domain", "add", "table", "mirror"]:
            for a, b in zip(
                fit(m, np.ones(self.s.shape), self.s),
                fit(m, np.where(self.s, 1.0, 20.0), self.s),
            ):
                np.testing.assert_array_equal(a, b)

    def test_product(self):
        y = np.arange(1, 9)[:, None] * np.arange(1, 17)
        a, b = fit("mirror", y, self.s)
        np.testing.assert_allclose(a * b, y)

    def test_scan(self):
        np.testing.assert_allclose(
            scan(np.log(2), [0], np.zeros((2, 1), int), np.ones((2, 1))),
            [[1.5], [2.25]],
        )
