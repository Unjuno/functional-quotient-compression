from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ("mirror", "two", "full")],
            [1632, 1568, 5248],
        )

    def test_prefix(self):
        f = Model("mirror")
        w = f.weights().detach()
        with t.no_grad():
            f.left[:, 2] += 1
        t.testing.assert_close(w[:3], f.weights()[:3])
        self.assertFalse(t.equal(w[3], f.weight(3)))

    def test_reverse(self):
        self.assertEqual(len(Model("mirror").dump()), len(Model("reverse").dump()))
