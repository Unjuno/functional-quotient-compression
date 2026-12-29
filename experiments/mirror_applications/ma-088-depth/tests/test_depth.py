from depth import *
import unittest


class Check(unittest.TestCase):
    def test_replay(self):
        for m in modes:
            b = pack(m, init(m, t.randn(1, 8, 8)))
            self.assertEqual(pack(*unpack(b)), b)

    def test_batch(self):
        for m in modes:
            p = init(m, t.randn(1, 8, 8))
            for a in p[1:]:
                a.normal_()
            x = t.randn(3, 12, 8)
            t.testing.assert_close(
                apply(m, p, x, t.arange(3)),
                t.stack([apply(m, p, x[i], i) for i in range(3)]),
            )

    def test_prefix(self):
        p = init("mirror", t.randn(1, 8, 8))
        p[1].normal_()
        x = t.randn(5, 8)
        assert t.equal(run("mirror", p, x)[:4], run("last", p, x)[:4])
