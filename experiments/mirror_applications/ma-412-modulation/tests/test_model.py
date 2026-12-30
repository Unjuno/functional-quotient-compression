from bench import *
import unittest


class Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.r = {r["mode"]: r for r in run(1, "aligned")}

    def test_size(self):
        self.assertEqual(self.r["mirror"]["model"], 4608)

    def test_exact(self):
        self.assertLess(self.r["mirror"]["error"], 1e-9)

    def test_bound(self):
        ids, c = compact(np.ones((16, 32, 32), "f") * 2)
        self.assertTrue(all(len(np.unique(i)) == 8 for i in ids))
        self.assertLessEqual(c.max(), 1)
