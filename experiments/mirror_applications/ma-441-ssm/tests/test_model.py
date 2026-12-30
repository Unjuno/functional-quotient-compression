from bench import *
import unittest


class Test(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(len(memory("mirror")[0].tobytes()), 64)

    def test_delta(self):
        v = np.ones((32, 16), "f")
        k = v / 4
        np.testing.assert_array_equal(
            write("delta", memory("delta"), 0, k, v, np.eye(16)), v
        )

    def test_slot(self):
        h = memory("table")
        v = np.ones((32, 16), "f")
        write("table", h, 3, v, v, np.eye(16))
        self.assertEqual(h[:, 0].sum(), 0)
