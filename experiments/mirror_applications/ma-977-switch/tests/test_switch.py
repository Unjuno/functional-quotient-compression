import unittest
import numpy as np
import switch as s


class Test(unittest.TestCase):
    def test_decode(self):
        q = np.zeros((32, 64), "<u2")
        q[:, ::8] = np.arange(32)[:, None]
        j = np.arange(31, -1, -1)
        for m in s.modes:
            np.testing.assert_equal(s.decode(s.pack(m, q, j)), q[j])

    def test_threshold(self):
        self.assertEqual(s.cost(8, 64, 1)["dwell90"], 972)
        self.assertLess(s.cost(8, 971, 1)["throughput"], 9e7)

    def test_energy(self):
        self.assertAlmostEqual(s.cost(8, 64, 1)["j_per_vector"] * 1e12, 331)
