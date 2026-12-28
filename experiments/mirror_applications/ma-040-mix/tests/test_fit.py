from lora import *
import unittest


class Check(unittest.TestCase):
    def test_retention(self):
        self.assertEqual(len(list(world(40000, "mixed"))), 48)

    def test_private(self):
        f = basis(np.eye(4, 32), np.eye(32, 4))
        self.assertEqual(len(encode("mirror", 0, np.eye(32), f)), 1025)

    def test_angle(self):
        f = basis(np.eye(4, 32), np.eye(32, 4))
        self.assertEqual(len(encode("mirror", 0, f[1], f)), 5)
