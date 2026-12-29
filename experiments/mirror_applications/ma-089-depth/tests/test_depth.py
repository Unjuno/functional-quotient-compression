from depth import *
import unittest


class Check(unittest.TestCase):
    def test_pack(self):
        for m in modes:
            b = pack(m, init(m, t.randn(6, 8, 8), t.rand(6, 1, 1)))
            self.assertEqual(pack(*unpack(b)), b)

    def test_merge(self):
        p = init("merged", t.randn(6, 8, 8), t.ones(6, 1, 1))
        self.assertEqual(p[1].sum(), 6)
        self.assertEqual(len(p[0]), 3)

    def test_batch(self):
        for m in modes:
            p = init(m, t.randn(6, 8, 8), t.rand(6, 1, 1))
            x = t.randn(3, 12, 8)
            t.testing.assert_close(
                apply(m, p, x, t.arange(3)),
                t.stack([apply(m, p, x[j], j) for j in range(3)]),
            )
