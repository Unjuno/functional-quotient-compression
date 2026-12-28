import unittest
from suite import t, rotate, pack, unpack


class Check(unittest.TestCase):
    def test_rotation(self):
        x = t.randn(3, 64)
        t.testing.assert_close(rotate(rotate(x)), x)

    def test_bytes(self):
        for m in ["int4", "mirror"]:
            s, q = pack(t.randn(13, 64), m)
            self.assertEqual(q.nbytes + s.nbytes, 13 * 36)

    def test_error(self):
        x = t.randn(10, 64)
        x[0] = 0
        for m in ["int8", "int4", "mirror"]:
            p = pack(x, m)
            self.assertTrue(((unpack(p, m) - x).abs() <= p[0] * 0.71 + 1e-6).all())
