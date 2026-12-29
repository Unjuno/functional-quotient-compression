import unittest
from scan import run


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.d = {
            k: {r["mode"]: r for r in run(9, k, False)} for k in ("aligned", "private")
        }

    def test_shared(self):
        for m in ("mirror", "heads"):
            self.assertLess(self.d["aligned"][m]["nmse"], 1e-10)

    def test_private(self):
        self.assertLess(self.d["private"]["separate"]["nmse"], 1e-10)
        self.assertGreater(self.d["private"]["mirror"]["nmse"], 0.1)

    def test_bytes(self):
        a = self.d["aligned"]
        self.assertEqual(a["separate"]["model"], a["mirror"]["model"])
        self.assertEqual(a["separate"]["state"], 4 * a["mirror"]["state"])
