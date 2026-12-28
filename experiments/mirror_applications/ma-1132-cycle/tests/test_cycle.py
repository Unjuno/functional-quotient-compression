from cycle import *
import unittest


class Test(unittest.TestCase):
    def test_collision(self):
        self.assertEqual(clip8(t.tensor(0.6)), clip8(t.tensor(0.9)))
        self.assertEqual(clip8(t.tensor(0.1)), clip8(t.tensor(0.1001)))

    def test_sign(self):
        a = Model("signed")
        b = Model("unsigned")
        b.load_state_dict(a.state_dict())
        x = t.rand(3, 3)
        i = t.arange(3)
        e = t.rand(3, 2)
        self.assertTrue(t.equal(a(x, i, e, 0), b(x, i, e, 0)))
        with t.no_grad():
            b.code.neg_()
        self.assertTrue(t.equal(a(x, i, e, 1), b(x, i, e, 1)))

    def test_size(self):
        self.assertEqual(codec(Model("signed"), {})[1], codec(Model("unsigned"), {})[1])
