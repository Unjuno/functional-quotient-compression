from depth import *
import unittest


class Check(unittest.TestCase):
    def test_replay(self):
        for m in modes:
            b = pack(m, init(m))
            self.assertEqual(pack(*unpack(b)), b)

    def test_batch(self):
        for m in modes:
            p = init(m)
            for a in p[1:]:
                a.normal_()
            x = t.randn(4, 2, 6, 8)
            t.testing.assert_close(
                apply(m, p, x, t.arange(4)),
                t.stack([apply(m, p, x[i], i) for i in range(4)]),
            )

    def test_zero(self):
        p = init("mirror")
        x = t.randn(2, 6, 8)
        t.testing.assert_close(run("mirror", p, x), run("tied", p, x))
