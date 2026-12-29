from memory import *
import unittest


class Test(unittest.TestCase):
    def test_aligned(self):
        r = list(run(153000, "aligned"))
        self.assertEqual(r[-1]["recall"], r[1]["recall"])

    def test_walsh(self):
        s = signs("walsh", np.arange(4))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(4))

    def test_private(self):
        r = list(run(153000, "private"))
        self.assertLess(r[-1]["recall"], 0.3)
