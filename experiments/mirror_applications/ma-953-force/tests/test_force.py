from force import *
import unittest


class Checks(unittest.TestCase):
    def test_split(self):
        a, b, c = world(9)
        self.assertTrue((a[0] != a[1]).all() and (b[0] == b[1]).all())

    def test_direction(self):
        i, j, x, y = world(3)[1]
        for m in MODES:
            p = init(m)
            t.testing.assert_close(predict(m, p, i, j, -x), -predict(m, p, i, j, x))

    def test_equal(self):
        self.assertEqual(
            len(pack("mirror", init("mirror"))), len(pack("gain", init("gain")))
        )
