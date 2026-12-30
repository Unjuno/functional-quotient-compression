from bench import *
import unittest


class Test(unittest.TestCase):
    def test_unique(self):
        for a in tables(16, "mirror", None):
            self.assertEqual(len(np.unique(a, axis=0)), 16)

    def test_rate(self):
        self.assertEqual(sum(a.shape[1] for a in tables(16, "mirror", None)), 32)

    def test_clean(self):
        c = tables(16, "mirror", None)
        i = np.arange(256)
        x = np.zeros((256, 16))
        b = pack("mirror", x[:16], x, c)
        np.testing.assert_array_equal(
            decode(
                b,
                x,
                np.packbits(np.column_stack([c[0][i // 16], c[1][i % 16]]), axis=1),
            )[0],
            i,
        )
