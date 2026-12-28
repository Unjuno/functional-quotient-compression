from graph import *
import unittest


class Test(unittest.TestCase):
    def test_geometry(self):
        L = lap(parents)
        np.testing.assert_allclose(L, L.transpose(0, 2, 1))
        self.assertTrue((np.linalg.matrix_rank(L) == 7).all())
        self.assertTrue((L.sum(-1) == 0).all())

    def test_holdout(self):
        d = [tuple(sorted(-x.diagonal())) for x in lap(parents)]
        self.assertFalse(set(d[:3]) & set(d[3:5]))

    def test_decode(self):
        p = parents[:1]
        rng = np.random.default_rng(4)
        w, _ = body(rng, p, (0.8, 1.2), (0.8, 1.2))
        np.testing.assert_allclose(codec("pca2", p, fit("pca2", w, w))[1], w, rtol=1e-6)

    def test_energy(self):
        x = np.ones((1, 1, 1, 8, 2))
        self.assertEqual(energy(x, lap(parents[:1]), np.ones((1, 8))).item(), 12)

    def test_batch(self):
        L = lap(parents[:2])
        w = np.ones((2, 8, 5))
        q = np.ones((2, 4, 8))
        a = rollout(L, w, q, q, np.ones((5, 2, 4, 8)))
        self.assertEqual(a.shape, (5, 2, 4, 8, 2))
