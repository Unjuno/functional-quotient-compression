import unittest
from bench import run


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = {t["mode"]: t for t in run(831000, "aligned")}

    def test_fusion(self):
        self.assertLess(self.r["mirror"]["error"], 1e-5)

    def test_equal(self):
        self.assertEqual(
            len({self.r[k]["model"] for k in ["film", "hyper", "mirror"]}), 1
        )

    def test_stress(self):
        r = {t["mode"]: t for t in run(831000, "stress")}
        self.assertAlmostEqual(r["mirror"]["error"], r["hyper"]["error"], places=5)
