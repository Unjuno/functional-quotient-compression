from adapters import t, pair, seen, idx, Model, MODES, pack, restore
import unittest


class Check(unittest.TestCase):
    def test_split(self):
        self.assertEqual(seen.sum(), 48)
        self.assertEqual(idx[seen].unique().numel(), 14)

    def test_pair(self):
        x = t.randn(8, 3, 8)
        d = t.randn(8, 1, 4)
        t.testing.assert_close(x, pair(pair(x, d, "mirror"), d, "mirror", True))

    def test_reload(self):
        for m in MODES:
            a = Model(m)
            x = t.randn(64, 3, 8)
            t.testing.assert_close(a(x, slice(None)), restore(pack(a))(x, slice(None)))
