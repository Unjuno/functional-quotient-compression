from bench import *
import unittest


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = {a["mode"]: a for a in run(1, "aligned")}

    def test_hit(self):
        self.assertEqual(self.r["mirror"]["hits"], 8)

    def test_size(self):
        self.assertEqual(self.r["mirror"]["model"], 4736)

    def test_fit(self):
        self.assertLess(self.r["mirror"]["error"], 1e-10)
