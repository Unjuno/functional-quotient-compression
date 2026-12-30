import unittest, bench as b, torch


class Check(unittest.TestCase):
    def setUp(self):
        self.p = [b.rand(4, 32), b.rand(32, 32) / 6, b.rand(32), b.rand(32, 4)]
        self.x = b.data(12)[0]

    def test_split(self):
        x, p = self.x, self.p
        torch.testing.assert_close(b.tail(p, x, 0), b.tail(p, x[4:], b.scan(p, x[:4])))

    def test_frame(self):
        for v in b.discover(self.p, self.x):
            torch.testing.assert_close(v.T @ v, torch.eye(4))

    def test_load(self):
        torch.testing.assert_close(self.p, b.load(b.pack(*self.p)))
