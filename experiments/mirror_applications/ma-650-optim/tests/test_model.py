import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_involution(self):
        x = b.rand(256)
        self.assertTrue(torch.equal(x, x * b.codes(9)[2] * b.codes(9)[2]))

    def test_collision(self):
        c = b.codes(1)
        self.assertEqual((b.read(c[0], "mirror", 1, c, None) ** 2).sum(), 256)

    def test_reset(self):
        self.assertEqual(b.read(None, "reset", 0, None, None).sum(), 0)
