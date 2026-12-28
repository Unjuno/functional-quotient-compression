from rare import *
import unittest


class Test(unittest.TestCase):
    def test_scope(self):
        p = init("mirror", 5, 6, 2)
        i = t.tensor([0, 1])
        t.testing.assert_close(score("mirror", p, i)[2:], score("shared", p, None)[2:])

    def test_gate(self):
        p = init("mirror", 5, 6, 2)
        i = t.tensor([0, 1])
        z = score("shared", p, None)
        t.testing.assert_close(score("mirror", p, i)[z <= 0], z[z <= 0])

    def test_cost(self):
        self.assertEqual(init("mirror", 14, 55, 22)[-1].numel(), 22 * 64)
