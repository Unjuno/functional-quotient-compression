import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_scale(self):
        a = torch.ones(2, 3)
        torch.testing.assert_close(
            b.trajectory(a, a, []), b.trajectory(a * 4, a * 4, [])
        )

    def test_bound(self):
        a = torch.rand(2, 16)
        t = b.trajectory(a, torch.ones(2, 1), [torch.zeros(1)] * 2)
        self.assertTrue((t[1:] <= t[:-1]).all())

    def test_bank(self):
        a = b.rand(4, 10, 8)
        self.assertTrue(torch.equal(a, b.load(b.pack(a))[0]))
