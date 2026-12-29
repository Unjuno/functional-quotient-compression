import unittest
from conv import *


class Test(unittest.TestCase):
    def setUp(self):
        self.w = orbit(t.randn(16, 8, 3, 3))

    def test_bytes(self):
        self.assertEqual(len(export("mirror", self.w)), 4800)

    def test_symmetry(self):
        x = t.randn(2, 8, 6, 6)
        for m in ("global", "mirror", "cache", "c4"):
            t.testing.assert_close(
                load(export(m, self.w))[0](x), load(export("full", self.w))[0](x)
            )

    def test_cache(self):
        self.assertEqual(load(export("cache", self.w))[1], 18432)
