from grid import *
import unittest


class Tests(unittest.TestCase):
    def test_split(self):
        a, p, x, q, y = dataset("ofc", 1148)
        self.assertEqual(len(q), 9)
        self.assertFalse(set(map(tuple, p)) & set(map(tuple, q)))
        for i in [0, 1]:
            self.assertTrue(set(q[:, i]) <= set(p[:, i]))

    def test_rank(self):
        a, p, *_ = dataset("ofc", 1148)
        f = matrix("view", a, p)
        self.assertEqual(np.linalg.matrix_rank(f), f.shape[1])

    def test_envelope(self):
        d = dataset("ofc", 1148)
        s = fit("view", [d])
        out = predict("view", s, 0, d[3])
        np.testing.assert_allclose(
            features(out)[:, 64:],
            (matrix("view", s[0], d[3]) @ s[2])[:, 64:],
            atol=0.001,
        )
