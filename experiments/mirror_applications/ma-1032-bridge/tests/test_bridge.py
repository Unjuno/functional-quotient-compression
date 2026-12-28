import unittest
import numpy as np
import bridge as b


class Test(unittest.TestCase):
    def test_shapes(self):
        r = np.random.default_rng(1032)
        x = r.normal(size=(32, 512))
        y = r.normal(size=(32, 260))
        for m in b.modes:
            a = b.fit(m, x, y)
            q, j = b.predict(a, x[:4], y[:4, :256])
            self.assertEqual(q.shape, (4, 256))
            self.assertEqual(j.shape, (4,))

    def test_metric(self):
        a = np.eye(32, dtype=bool)
        self.assertEqual(b.metric(a, a), (1, 1))

    def test_pointer(self):
        r = np.random.default_rng(1032)
        x = r.normal(size=(32, 512))
        y = r.normal(size=(32, 260))
        a = b.fit("native", x, y)
        np.testing.assert_equal(b.predict(a, x[:4], y[:4, :256])[0], y[:4, :256])
