import unittest, numpy as np
from bench import rotate, run


class Test(unittest.TestCase):
    def test_identity(self):
        x = np.arange(128)
        np.testing.assert_equal(rotate(x, 1, 0), x)

    def test_quarter(self):
        np.testing.assert_equal(rotate(np.arange(128), 0, 1)[:2], [-1, 0])

    def test_replay(self):
        r = list(run(240000, "stress"))
        self.assertLess(max(x["nmse"] for x in r), 1e-10)
        self.assertEqual(r[1]["model"], 198784)
