from schedule import *
import unittest


class Checks(unittest.TestCase):
    def test_fork(self):
        w, b, o, x = world(1)
        x[:100] = x[:100, :1]
        np.testing.assert_allclose(
            *[restore(pack(m, w, b, o))(x, 100) for m in ("mirror", "table")], atol=1e-6
        )

    def test_causal(self):
        w, b, o, x = world(1)
        f = restore(pack("mirror", w, b, o))
        z = f(x, 0)
        x[100:, 0] += 1
        np.testing.assert_array_equal(f(x, 0)[:100], z[:100])

    def test_size(self):
        w, b, o, x = world(2)
        self.assertEqual(len(pack("mirror", w, b, o)), 18466)
