from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_identity(self):
        x = t.randn(16, 16)
        self.assertTrue(t.equal(rot(x, t.zeros(8)), x))

    def test_slots(self):
        f = Model("mirror")
        f(t.randn(2, 16), 1).sum().backward()
        self.assertEqual(f.a.grad[0].norm(), 0)
        self.assertGreater(f.a.grad[1].norm(), 0)

    def test_bytes(self):
        self.assertEqual(len(Model("bias").dump()), len(Model("mirror").dump()))
