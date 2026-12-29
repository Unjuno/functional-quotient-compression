from memory import *
import unittest


class Test(unittest.TestCase):
    def test_nibbles(self):
        k = np.random.default_rng(152000).normal(size=(128, 64)).astype("f")
        a = quant(k, 7)
        self.assertEqual(a[0].nbytes, 4096)
        np.testing.assert_allclose(decode("mirror", a), np.rint(k / a[1]) * a[1])

    def test_zero(self):
        np.testing.assert_equal(decode("mirror", quant(np.zeros((128, 64), "f"), 7)), 0)

    def test_aligned(self):
        r = list(run(152000, "aligned"))
        self.assertEqual(r[-1]["recall"], r[1]["recall"])
