from bench import *
import unittest


class Test(unittest.TestCase):
    def pred(self, z):
        return decode(pack("m", [], [np.eye(2)] * 3 + [z]), np.eye(2))

    def test_constant(self):
        np.testing.assert_allclose(
            self.pred(np.ones((4, 2))), self.pred(np.ones((1, 2)))
        )

    def test_mix(self):
        a = np.zeros((1, 2))
        np.testing.assert_allclose(
            self.pred(np.vstack([a, a + 1])),
            (self.pred(a) + self.pred(a + 1)) / 2,
            atol=1e-6,
        )

    def test_nonlinear(self):
        a = np.zeros((1, 2))
        self.assertFalse(
            np.allclose(self.pred(np.vstack([a, a + 2])), self.pred(a + 1))
        )
