from echo import np, shift, encode, restore, MODES
import unittest


class Echo(unittest.TestCase):
    def test_shift(self):
        np.testing.assert_array_equal(shift(np.arange(4), -1), [1, 2, 3, 0])

    def test_delta(self):
        a = np.zeros((24, 16000))
        a[np.arange(24), np.arange(24) + 100] = 1
        for m in MODES:
            np.testing.assert_array_equal(restore(encode(m, 1, a[:4], a[4:])), a[4:])

    def test_budget(self):
        a = np.ones((24, 16000))

        def size(m, k):
            return len(encode(m, k, a[:4], a[4:]))

        self.assertEqual(size("mirror", 512) - size("standalone", 1046), 40)
