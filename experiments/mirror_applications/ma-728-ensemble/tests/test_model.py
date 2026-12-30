import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_medoid(self):
        self.assertEqual(len(set(b.select(torch.zeros(16, 2, 3)))), 4)

    def test_ece(self):
        self.assertEqual(b.ece(torch.eye(3)[None], torch.arange(3)), 0)

    def test_split(self):
        x, y = b.data(728000, "aligned")
        z, t = b.data(728000, "stress")
        torch.testing.assert_close(y[:-1024], t[:-1024])
        torch.testing.assert_close(x[-1024:] * 2, z[-1024:])
