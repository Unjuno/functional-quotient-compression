import unittest
from bench import *


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = {t["mode"]: t for t in run(850000, "aligned")}

    def test_private(self):
        self.assertEqual(self.r["mirror"]["leak"], 0)

    def test_alias(self):
        self.assertGreater(self.r["hash"]["leak"], 0)

    def test_dense(self):
        self.assertAlmostEqual(
            self.r["mirror"]["error"], self.r["dense"]["error"], places=5
        )
