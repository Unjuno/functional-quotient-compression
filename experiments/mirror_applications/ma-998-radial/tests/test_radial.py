import unittest
import torch as t
import radial as r


class Test(unittest.TestCase):
    def test_split(self):
        a, b = r.world(998, 0)
        self.assertTrue((a[0] != a[1]).all() and (b[0] == b[1]).all())

    def test_force(self):
        i, j, x, e, f = r.world(998, 0)[1]
        p = r.init("mirror")
        p[1].normal_(0, 0.1)
        fn = lambda x: r.evaluate(lambda d: r.energy("mirror", p, i, j, d), x)
        _, v = fn(x)
        dx = t.zeros_like(x)
        dx[:, :, 0, 0] = 0.001
        t.testing.assert_close(
            (fn(x - dx)[0] - fn(x + dx)[0]) / 0.002,
            v[:, :, 0, 0],
            atol=0.0002,
            rtol=0.002,
        )

    def test_payload(self):
        for m in r.modes:
            p = r.init(m)
            b, n, q = r.payload(m, p)
            self.assertEqual(m, n)
            self.assertEqual(len(b), 128 + 4 * sum(a.numel() for a in p))
