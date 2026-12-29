from bench import *
import unittest


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = {r["mode"]: r for r in run(2, "aligned")}

    def test_size(self):
        self.assertEqual(self.r["mirror"]["model"], 1280)

    def test_signed(self):
        self.assertLess(self.r["mirror"]["error"], 1e-8)

    def test_cross(self):
        self.assertGreater(self.r["factor"]["interference"], 0.1)
