from compose import *
import unittest


class Checks(unittest.TestCase):
    def test_alias(self):
        p = new("gains")
        c = t.randn(4, 5, 64)
        for j in SETS + [(0, 1, 2, 3)]:
            t.testing.assert_close(inject("gains", p, c, j), inject("fused", p, c, j))

    def test_mask(self):
        c = t.randn(4, 5, 64)
        for m in MODES:
            p = new("gains" if m == "fused" else m)
            z = inject(m, p, c, (0, 1))
            c[2] += 1
            t.testing.assert_close(z, inject(m, p, c, (0, 1)))

    def test_no_train_four(self):
        self.assertEqual(max(map(len, SETS)), 2)
