from bench import *
import unittest


class Test(unittest.TestCase):
    def test_rank(self):
        ids = list(reversed(range(64)))
        self.assertEqual(unpack(pack(ids)), ids)

    def test_duplicate(self):
        a = np.zeros((8, 64, 24), "<f4")
        a[1, 2, 0] = -0.0
        self.assertEqual(decode(encode(a, "mirror")).tobytes(), a.tobytes())

    def test_size(self):
        a = list(run(1, "aligned"))[-1]
        self.assertEqual(a["model"], 6792)
