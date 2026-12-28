import unittest
import listener as l
import numpy as np


class Test(unittest.TestCase):
    def test_split(self):
        self.assertFalse(set(l.support) & set(l.held))
        self.assertEqual(len(l.held), 788)

    def test_sparse(self):
        bank = np.zeros((1, 793, 2, 105), "f")
        y = np.arange(210, dtype="f").reshape(2, 105) + bank[0, l.support]
        b = l.pack("mirror", bank, None, y)
        self.assertEqual(len(b), 113)
        p = l.predict(b, bank, None)
        self.assertEqual(np.count_nonzero(p[0]), 16)
        np.testing.assert_equal(p[0].flatten()[-16:], np.arange(194, 210))

    def test_kernel(self):
        np.testing.assert_allclose(np.diag(l.kernel(np.eye(3), np.eye(3))), 1)
