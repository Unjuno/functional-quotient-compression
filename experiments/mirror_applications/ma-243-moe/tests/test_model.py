from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(len(Model("gain").dump()), len(Model("mirror").dump()))

    def test_identity(self):
        x = t.randn(16, 12)
        t.manual_seed(1)
        a = Model("mirror")
        t.manual_seed(1)
        b = Model("tied")
        self.assertTrue(t.equal(a(x)[0], b(x)[0]))

    def test_router(self):
        a = Model("lowrank")
        self.assertEqual(a.r.numel() + a.q.numel(), 72)
        self.assertEqual(Model("independent").r.numel(), 144)
