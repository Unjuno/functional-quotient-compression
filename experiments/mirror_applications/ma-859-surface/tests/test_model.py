import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_weights(self):
        torch.testing.assert_close(chart("mirror").sum(1), torch.ones(16))

    def test_rank(self):
        self.assertEqual(torch.linalg.matrix_rank(chart("mirror")), 6)

    def test_seed(self):
        p = [rand(96), rand(96), rand(4, 96)]
        self.assertTrue(torch.equal(decode("swag", p), decode("swag", p)))
