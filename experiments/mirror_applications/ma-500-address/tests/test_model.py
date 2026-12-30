from bench import *
import unittest


class Test(unittest.TestCase):
    def test_unique(self):
        self.assertEqual(len(np.unique(walsh(32)[:, :25], axis=0)), 32)

    def test_budget(self):
        self.assertTrue(all(r["bits"] == 204800 for r in run(42, "aligned")))

    def test_clean(self):
        a = walsh(16)
        g = np.arange(32) // 16
        b = pack("mirror", np.eye(32, 16), g, [a, np.tile(a, (1, 2))])
        raw = np.packbits(np.tile(a, (2, 2)), axis=1)
        np.testing.assert_array_equal(decode(b, raw, np.packbits(g))[0], np.arange(32))
