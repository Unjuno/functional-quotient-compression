import unittest
import orbit as o
import torch as t


class Test(unittest.TestCase):
    def test_cycle(self):
        a = o.cyclic(t.randn(16, 8))
        self.assertTrue(t.equal(a, a.roll((1, 1), (-2, -1))))

    def test_sink(self):
        a = o.sink(0.1 * t.randn(16, 8, 8))
        for k in [-1, -2]:
            t.testing.assert_close(a.sum(k), t.ones(16, 8))

    def test_payload(self):
        for m, s in o.shapes.items():
            p = [t.randn(d) for d in s]
            b = o.pack(m, p)
            self.assertEqual(len(b), 128 + 4 * sum(a.numel() for a in p))
            n, q = o.unpack(b)
            self.assertEqual(n, m)
            for a, c in zip(p, q):
                self.assertTrue(t.equal(a, c))
