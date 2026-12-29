from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            len(dump("mirror", t.zeros(1, 16, 16), t.zeros(4, 8), list(range(4)))), 1284
        )

    def test_support(self):
        w = maps("phase", t.ones(1, 4, 16), None, range(4))
        self.assertTrue(t.equal(w.sum(0), t.ones(16, 16)))

    def test_composition(self):
        w = t.randn(1, 16, 16)
        z = maps("phase", w, None, range(4))
        self.assertTrue(t.equal(z[1].roll(8, 0), z[3]))
