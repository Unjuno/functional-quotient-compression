import mri as m
import unittest
import torch as t


class Test(unittest.TestCase):
    def test_split(self):
        x, k, a, h = m.cases(1, 1, 5, m.sens(1))
        self.assertTrue((a.sum(-1) == 8).all())
        self.assertTrue((h.sum(-1) == 1).all())
        self.assertFalse((h & ~a).any())

    def test_dc(self):
        s = m.sens(1)
        x, k, a, h = m.cases(1, 1, 5, s)
        y, z = m.reconstruct(m.Prior(), "shared", None, s, k, a)
        self.assertTrue(t.equal(z * a, k))

    def test_ssim(self):
        x = t.rand(3, 32, 32)
        self.assertAlmostEqual(m.score(x, x)[1], 1, places=5)
