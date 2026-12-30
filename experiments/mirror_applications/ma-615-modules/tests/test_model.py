import unittest, bench, numpy as np


class Tests(unittest.TestCase):
    def check(self, r):
        for m in ["raw", "whole", "mirror", "pairs", "zip"]:
            np.testing.assert_array_equal(bench.decode(m, bench.encode(m, r)), r)

    def test_single(self):
        self.check(np.zeros((256, 12)))

    def test_random(self):
        self.check(np.random.default_rng(3).integers(8, size=(256, 12)))

    def test_bytes(self):
        self.assertEqual(len(bench.encode("raw", np.zeros((256, 12)))), 1152)
