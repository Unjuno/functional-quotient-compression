from adapt import *
import unittest


class Test(unittest.TestCase):
    def test_split(self):
        y = dataset(False)[2]
        i, k, o = split(y, 746, 0)
        self.assertFalse(k[i].any())
        self.assertTrue(t.equal(o > 0, y[i]))
        self.assertEqual(int(((o > 0) & (o <= 8)).sum()), 72)

    def test_alias(self):
        e = t.randn(14, 16)
        a = t.randn(9, 8)
        t.testing.assert_close(
            score("mirror", e, a), score("complex", e, t.cat([a.cos(), a.sin()], 1))
        )

    def test_freeze(self):
        e = t.randn(14, 16)
        old = e.clone()
        fit("mirror", dataset(False)[2][:9], e)
        t.testing.assert_close(e, old)
