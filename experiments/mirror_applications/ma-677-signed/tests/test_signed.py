from signed import *
import unittest


class Checks(unittest.TestCase):
    def test_mask(self):
        x = t.ones(12, 3, 12)
        p = new("mirror", 1)
        p[0].fill_(1)
        self.assertFalse(predict("mirror", p, x)[1].any())
        self.assertTrue(predict("mirror", p, -x)[1].all())

    def test_bytes(self):
        self.assertEqual(len(pack("mirror", 2, new("mirror", 2))), 3843)

    def test_reload(self):
        x = data(3)[0]
        for m in MODES:
            r = 0 if m in ("relu", "fold") else 2
            p = new(m, r)
            t.testing.assert_close(
                predict(m, p, x)[0], predict(*restore(pack(m, r, p)), x)[0]
            )
