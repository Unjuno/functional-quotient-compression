import unittest
from bench import run


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = {r["mode"]: r for r in run(7, "aligned")}

    def test_accuracy(self):
        for k, r in self.d.items():
            self.assertLess(r["nmse"], 1e-4 if k == "int8" else 1e-10)

    def test_storage(self):
        self.assertEqual(self.d["hot"]["cache"], 4 * 65537)
        self.assertEqual(self.d["int8"]["model"], 128 + 65536 + 4 + 2048)

    def test_misses(self):
        r = self.d["lazy"]
        self.assertEqual(128 * (1 - r["hit"]), r["unique"])
