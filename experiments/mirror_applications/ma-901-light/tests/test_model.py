import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_rays(self):
        self.assertTrue(((rays() >= 0) & (rays() < 2048)).all())

    def test_normals(self):
        torch.testing.assert_close(xyz().norm(dim=1), torch.ones(2048))

    def test_factor(self):
        x = rand(12, 4) @ rand(4, 128)
        a, b = factor(x, 4)
        torch.testing.assert_close(a @ b, x, atol=1e-5, rtol=1e-5)
