from bench import *
import unittest


class Test(unittest.TestCase):
    def test_last(self):
        np.testing.assert_array_equal(last(np.array([0, 1, 0])), [2, 1])

    def test_orthogonal(self):
        k = np.eye(4)
        w = np.zeros_like(k)
        for m in ["mirror", "joint", "add", "sequential", "dedup"]:
            np.testing.assert_allclose(
                decode(pack(m, [], edit(m, w, k, k, np.arange(4), k)), k), k
            )

    def test_interference(self):
        k = np.ones((2, 1))
        p = edit("mirror", np.zeros((1, 1)), k, k, np.arange(2), np.eye(1))
        self.assertEqual(decode(pack("mirror", [], p), k)[0, 0], 2)
