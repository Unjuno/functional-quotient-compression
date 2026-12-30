from bench import *
import unittest


class Test(unittest.TestCase):
    def test_codes(self):
        s = signs(range(8))
        np.testing.assert_array_equal(s @ s.T, np.eye(8) * 16)

    def test_shared(self):
        x, n, b = solve(
            pack("shared", [0.75, 100, 1e-6], [np.eye(16)]), np.zeros((1, 16))
        )
        self.assertEqual(n, 1)

    def test_bias(self):
        ids = np.arange(8)

        def f(m, z):
            return solve(pack(m, [0.75, 100, 1e-6], [np.eye(16), z]), np.ones((1, 16)))[
                0
            ]

        np.testing.assert_array_equal(f("mirror", ids), f("bias", 0.75 * signs(ids)))
