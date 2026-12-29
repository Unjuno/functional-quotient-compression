from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        self.k = np.random.default_rng(2).normal(size=(8, 24, 8)).astype("f")

    def test_exact(self):
        self.k[2:] = rotate(self.k[np.arange(6) % 2], np.ones((6, 4)))
        np.testing.assert_allclose(
            bank("mirror", fit("mirror", self.k)), self.k, atol=1e-5
        )

    def test_size(self):
        self.assertEqual(
            [
                len(pack(m, 2, [np.eye(8), *fit(m, self.k)]))
                for m in ["mirror", "gain", "full"]
            ],
            [2048, 2048, 6528],
        )

    def test_rank(self):
        self.assertLess(rank(bank("two", fit("two", self.k))), 2.001)
