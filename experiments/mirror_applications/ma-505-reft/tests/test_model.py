from bench import *
import unittest


class Test(unittest.TestCase):
    y = np.eye(64)

    def test_budget(self):
        def size(m):
            return len(pack(m, [], fit(m, self.y, None)))

        self.assertEqual(size("mirror"), size("rank7"))

    def test_private(self):
        np.testing.assert_array_equal(
            decode(pack("private", [], [self.y]), np.zeros((1, 64)))[:, 0], self.y
        )

    def test_sparse(self):
        a, b, i, z = fit("mirror", self.y, None)
        self.assertEqual(z.size, 192)
