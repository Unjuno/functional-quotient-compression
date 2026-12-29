import unittest
from scan import run


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = {r["mode"]: r for r in run(9, "aligned", False)}

    def test_angles(self):
        self.assertLess(self.d["mirror"]["nmse"], 1e-10)

    def test_cache(self):
        self.assertEqual(self.d["fold"]["cache"], 384)

    def test_fold(self):
        r = next(r for r in run(8, "aligned", True) if r["mode"] == "mirror")
        self.assertLess(r["nmse"], 1e-9)
        self.assertLess(self.d["fold"]["nmse"], 1e-10)
