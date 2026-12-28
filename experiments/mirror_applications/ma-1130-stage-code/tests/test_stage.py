from stage import *
import unittest


class Test(unittest.TestCase):
    def test_excluded(self):
        i = t.arange(4)
        for c in range(5):
            k = knobs(i, t.full_like(i, c))
            self.assertTrue((k[i, i % 3] == 0).all())

    def test_neutral(self):
        y = t.rand(7, 3)
        self.assertTrue(t.equal(y, target(y, t.zeros_like(y))))

    def test_codes(self):
        self.assertEqual(codec(Stage("full"), {})[1] - codec(Stage("view"), {})[1], 92)
