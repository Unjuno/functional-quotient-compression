from bench import *
import unittest


class Test(unittest.TestCase):
    def test_identity(self):
        x = np.eye(16, dtype="f")[None].repeat(16, 0)
        np.testing.assert_equal(forward(x, "srh", 0, extract(x, "srh")), x)

    def test_size(self):
        self.assertEqual(
            len(pack("srh", 16, [np.ones((16, n)) for n in (16, 8, 4)])), 1920
        )

    def test_rotation(self):
        x = np.ones((16, 4, 16), "f")
        y = forward(x, "r", 0, [np.ones((16, 8))])
        np.testing.assert_allclose(np.linalg.norm(y, axis=2), 4)
