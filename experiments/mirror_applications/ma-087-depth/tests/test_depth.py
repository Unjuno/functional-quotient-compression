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
            x = t.randn(6, 12, 8)
            t.testing.assert_close(
                apply(m, p, x, t.arange(6)),
                t.stack([apply(m, p, x[i], i) for i in range(6)]),
            )

    def test_skip(self):
        y = run("hard", init("hard", t.randn(1, 8, 8)), t.randn(10, 8))
        assert t.equal(y[1], y[2]) and t.equal(y[4], y[5])
