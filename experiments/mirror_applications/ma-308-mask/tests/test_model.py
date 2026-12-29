from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_support(self):
        np.testing.assert_equal(shifts(np.arange(32) < 16, range(32)).sum(1), 16)

    def test_correction(self):
        self.assertEqual(len(list(run(308000, "aligned"))), 5)

    def test_bytes(self):
        t = np.tile(np.arange(32) < 16, (8, 1))
        self.assertEqual(
            len(dump("mirror", np.zeros((8, 32), "f"), np.ones((8, 32, 16), "f"), t)),
            3212,
        )
