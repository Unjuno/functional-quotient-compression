from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_turn(self):
        x = np.ones((1, 4, 32, 16), "f")
        y = x.copy()
        y[..., ::2] *= -1
        w = np.eye(16, dtype="f")
        np.testing.assert_allclose(
            read("mirror", w, x, write("mirror", w, x, y)), y, atol=1e-6
        )

    def test_state(self):
        self.assertEqual(
            len(dump("mirror", np.eye(16, dtype="f"), np.zeros((1, 4, 8), "f"))), 1280
        )

    def test_rank(self):
        x = np.tile(np.eye(16, dtype="f"), (1, 4, 2, 1))
        w = x[0, 0, :16]
        np.testing.assert_allclose(
            read("rank", w, x, write("rank", w, x, x + 1)), x + 1, atol=1e-5
        )
