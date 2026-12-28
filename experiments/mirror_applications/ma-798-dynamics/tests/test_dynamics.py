from dynamics import *
import unittest


class Checks(unittest.TestCase):
    def test_hold(self):
        c = codes()
        self.assertFalse((c[:16, None].abs() == c[None, 16:].abs()).all(-1).any())

    def test_identity(self):
        w, tr, _ = world(2)
        x, c, _ = tr
        p = w, t.randn(16, 8), t.randn(8, 16)
        t.testing.assert_close(
            rollout("mirror", p, x, c * 0), rollout("static", p, x, c * 0)
        )

    def test_payload(self):
        p = t.randn(16, 16), t.randn(16, 8), t.randn(8, 16)
        m, a, c = restore(pack("mirror", p))
        t.testing.assert_close(a, p)
        t.testing.assert_close(c, codes())
