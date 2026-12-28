from style import *
import unittest


class Test(unittest.TestCase):
    def test_lab(self):
        t.testing.assert_close(
            lab(t.ones(3)), t.tensor([100.0, 0.0, 0.0]), atol=0.001, rtol=0
        )
        t.testing.assert_close(lab(t.zeros(3)), t.zeros(3))

    def test_holdout(self):
        for i in range(2):
            self.assertNotIn((i, 1 - i), combos(i))
            self.assertIn((1 - i, i), combos(i))

    def test_size(self):
        self.assertEqual(codec(Net("view"), 0)[1], codec(Net("target"), 0)[1])
