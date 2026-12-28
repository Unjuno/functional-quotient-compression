from control import *
import unittest


class Test(unittest.TestCase):
    def test_state(self):
        p = init("mirror")
        c = t.randn(4, 5, 64)
        h = t.ones(5, 64)
        self.assertFalse(
            t.allclose(inject("mirror", p, c, h), inject("mirror", p, c, -h))
        )

    def test_size(self):
        self.assertEqual(len(pack("mirror", [], init("mirror"))), 4320)

    def test_shapes(self):
        for m in MODES:
            p = init(m)
            name, w, a = restore(pack(m, [t.zeros(1)] * 4, p))
            self.assertEqual([v.shape for v in a], [v.shape for v in p])
