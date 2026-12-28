from flow import np, pack, restore, score, MODES
import unittest


class Checks(unittest.TestCase):
    def test_zero(self):
        self.assertEqual(score(np.ones((2, 32)), np.ones((2, 8, 32))), (0, 0))

    def test_code(self):
        for m in MODES:
            p = pack(m, np.zeros((11, 32)), np.zeros((65, 32)), np.ones(32))
            z = restore(p)(np.ones((1, 11)), np.zeros((1, 8, 32)))
            np.testing.assert_allclose(z, int(m != "none"), atol=0.025)

    def test_nfe(self):
        v = np.zeros((65, 32))
        v[1:33] = np.eye(32)
        f = restore(pack("none", np.zeros((11, 32)), v, np.zeros(32)))
        np.testing.assert_allclose(f(np.zeros((1, 11)), np.ones((1, 8, 32))), 1.125**8)
