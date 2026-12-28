import unittest
import numpy as np
import shards as s


class Check(unittest.TestCase):
    def test_holdout(self):
        x = np.ones((4, 4, 32), "f")
        x[range(4), range(4)] = np.nan
        np.testing.assert_allclose(s.factors(x), 0.5)

    def test_product(self):
        x = np.random.default_rng(9).uniform(0.1, 3, (4, 4, 32)).astype("f")
        a, b = [
            s.transform(np.ones(32), m, s.fit(x, m, None), 0, 0)
            for m in ("product", "mirror")
        ]
        np.testing.assert_allclose(a, b, rtol=1e-6)

    def test_metric(self):
        self.assertEqual(s.score(np.arange(10), np.arange(10)), 1)
