import unittest
from tile import run


class Test(unittest.TestCase):
    def test_tail(self):
        self.check("stress")

    def test_full(self):
        self.check("aligned")

    def check(self, k):
        for r in run(5, k):
            if r["mode"] != "gain":
                self.assertLess(r["nmse"], 1e-5)

    def test_size(self):
        self.assertEqual(next(run(3, "aligned"))["model"], 262272)
