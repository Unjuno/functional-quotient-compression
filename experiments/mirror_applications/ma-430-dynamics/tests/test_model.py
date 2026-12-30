from bench import *
import unittest


class Test(unittest.TestCase):
    b = pack("mirror", [64, 1e-5, 1.5, 0.5, 2], [np.eye(3) * 0.7])
    u = np.array([[0, 0, 0], [0.1, 0.1, 0.1], [2, 2, 2]], "f")

    def test_zero(self):
        self.assertEqual(solve(self.b, self.u)[1][0], 1)

    def test_compaction(self):
        np.testing.assert_allclose(
            solve(self.b, self.u)[0],
            np.vstack([solve(self.b, x[None])[0] for x in self.u]),
            atol=1e-5,
        )

    def test_residual(self):
        x = solve(self.b, self.u)[0]
        self.assertLess(abs(np.tanh(0.7 * x + self.u) - x).max(), 1e-5)
