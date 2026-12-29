import unittest
from bench import run


class Test(unittest.TestCase):
    def test_small(self):
        self.check("stress")

    def test_batch(self):
        self.check("aligned")

    def check(self, k):
        for r in run(1, k):
            self.assertLess(r["nmse"], 1e-10)

    def test_storage(self):
        d = {r["mode"]: r for r in run(3, "stress")}
        self.assertEqual(d["fold"]["cache"], 524288)
        self.assertEqual(d["packed"]["model"], 67712)
