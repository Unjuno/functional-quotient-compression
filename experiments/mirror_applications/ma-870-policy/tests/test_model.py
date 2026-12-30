import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_last(self):
        x = np.zeros((64, 256), bool)
        x[-1, -1] = True
        self.assertTrue(np.array_equal(x, decode("mirror", encode("mirror", x))))

    def test_wire(self):
        x = np.zeros((64, 256), bool)
        self.assertEqual(play("packed", encode("packed", x), x.astype("f"))[1], 32768)

    def test_zlib(self):
        x = np.random.default_rng(3).random((64, 256)) < 0.5
        self.assertTrue(np.array_equal(x, decode("zlib", encode("zlib", x))))
