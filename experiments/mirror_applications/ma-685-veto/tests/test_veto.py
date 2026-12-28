from veto import *
import unittest


class Checks(unittest.TestCase):
    def test_cosine(self):
        k, *_ = world(2)
        np.testing.assert_allclose((k[:32] * k[32:]).sum(1), 0.75)

    def test_dual(self):
        k, v, x, *_ = world(3)
        np.testing.assert_array_equal(
            *[restore(pack(m, k, v))(x)[0] for m in ("dual", "margin")]
        )

    def test_reject(self):
        k, v, x, *_ = world(4)
        f = restore(pack("mirror", k, v))
        self.assertFalse(f(np.zeros((1, 32)))[0].any())
