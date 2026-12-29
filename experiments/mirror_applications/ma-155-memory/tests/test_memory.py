from memory import *
import unittest


class Test(unittest.TestCase):
    def test_aligned(self):
        r = list(run(155000, "aligned"))
        self.assertEqual(r[-1]["old"], r[3]["old"])

    def test_private(self):
        r = list(run(155000, "private"))
        self.assertEqual(r[-1]["new"], r[3]["new"])
        self.assertGreater(r[-1]["model"], r[3]["model"])

    def test_repeat(self):
        k = np.ones((128, 64), "f")
        b = append("mirror", None, k, None)
        b = append("mirror", b, -k, None)
        self.assertEqual(load(b)[1][4].size, 0)
