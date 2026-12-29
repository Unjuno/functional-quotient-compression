from bench import *
import unittest


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = {r["mode"]: r for r in run(3, "aligned")}

    def test_product(self):
        self.assertLess(self.r["mirror"]["error"], 1e-10)
        self.assertEqual(self.r["mirror"]["error"], self.r["server"]["error"])

    def test_bytes(self):
        self.assertEqual(self.r["mirror"]["model"], 5312)
        self.assertEqual(self.r["mirror"]["uplink"], 1280)

    def test_factor(self):
        self.assertGreater(self.r["factor"]["error"], 0.1)
