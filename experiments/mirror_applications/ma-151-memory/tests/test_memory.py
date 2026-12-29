from memory import *
import unittest


class Test(unittest.TestCase):
    def test_aligned(self):
        r = list(run(151000, "aligned"))
        self.assertEqual(r[-1]["changed"], r[0]["changed"])

    def test_walsh(self):
        s = signs("walsh", np.arange(2))
        np.testing.assert_equal(s @ s.T, 64 * np.eye(2))

    def test_private(self):
        r = list(run(151000, "private"))
        self.assertEqual(r[-1]["original"], r[0]["original"])
