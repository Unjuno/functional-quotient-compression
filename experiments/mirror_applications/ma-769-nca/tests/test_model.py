import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_draw(self):
        p = [b.rand(256, 2), torch.ones(1)]
        self.assertTrue(torch.equal(b.draw(p), b.draw(b.load(b.pack(*p)))))

    def test_zero(self):
        self.assertEqual(b.failure(torch.zeros(2, 8, 8), b.rand(2, 2)).sum(), 2)

    def test_ece(self):
        p = torch.tensor([0.0, 1.0])
        self.assertEqual(b.ece(p, p), 0)
