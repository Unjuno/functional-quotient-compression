from packet import *
import unittest


class Tests(unittest.TestCase):
    def test_width(self):
        p = np.ones((64, 4, 16), "f") / 16
        p[:32, 2:] = np.eye(16)[7]
        p[32:48, 1] = np.eye(16)[3]
        args = load(export("mirror", p))
        y = draw(*args, np.random.default_rng(1))
        self.assertTrue(np.all(np.diff(y[ctx < 32, 1:], axis=1) % 16 == 7))
        self.assertTrue(
            np.all(np.diff(y[(ctx >= 32) & (ctx < 48)], axis=1)[:, 0] % 16 == 3)
        )

    def test_entropy(self):
        self.assertAlmostEqual(
            -np.log(joint(np.ones((4, 16)), inc)).mean(), 4 * np.log(16)
        )

    def test_empty(self):
        p = np.zeros((64, 4, 16), "f")
        p[:, :, 0] = 1
        np.testing.assert_equal(
            draw(*load(export("mirror", p)), np.random.default_rng(1)), 0
        )
