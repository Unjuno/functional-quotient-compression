import unittest
from bench import run


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = {t["mode"]: t for t in run(825000, "aligned")}

    def test_fusion(self):
        self.assertAlmostEqual(
            self.r["mirror"]["error"], self.r["full"]["error"], places=5
        )

    def test_address(self):
        self.assertEqual(self.r["route"]["model"], 128 + 8192 + 32)

    def test_gain(self):
        self.assertEqual(self.r["mirror"]["model"] - self.r["route"]["model"], 64)
