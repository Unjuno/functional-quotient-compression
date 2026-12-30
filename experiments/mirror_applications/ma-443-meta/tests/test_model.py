from bench import *
import unittest


class Test(unittest.TestCase):
    x = np.ones((2, 8, 4))
    y = np.ones((2, 8, 1))

    def pred(self, m):
        return adapt(pack(m, [0.25, 0.04], [np.eye(4), np.eye(4)]), self.x, self.y)

    def test_update(self):
        np.testing.assert_allclose(self.pred("mirror"), 0.25)

    def test_ablate(self):
        np.testing.assert_allclose(self.pred("ablate"), 1)

    def test_ridge(self):
        np.testing.assert_allclose(
            adapt(pack("ridge", [0.25, 0.04], [np.eye(4)]), self.x, self.y), 8 / 32.04
        )
