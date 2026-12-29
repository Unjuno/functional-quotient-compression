from bench import *
import unittest


class Test(unittest.TestCase):
    def setUp(self):
        self.x = np.zeros((512, 32), "f")
        self.x[3] = 1
        self.p = np.zeros((16, 32), "f")
        self.w = np.ones((32, 8), "f")

    def test_single(self):
        z, _ = decode(encode("raw", self.x, self.p, self.w))
        np.testing.assert_equal(z[3], self.x[3])
        np.testing.assert_equal(z[8:], 0)

    def test_sizes(self):
        self.assertEqual(
            [len(encode(m, self.x, self.p, self.w)) for m in ["mirror", "fp32"]],
            [27776, 66688],
        )

    def test_fp(self):
        np.testing.assert_equal(
            decode(encode("fp32", self.x, self.p, self.w))[0], self.x
        )
