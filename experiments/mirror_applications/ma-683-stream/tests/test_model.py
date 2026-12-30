import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_scan(self):
        x = b.rand(4, 10, 32)
        torch.testing.assert_close(b.scan(x)[:, :3], b.scan(x[:, :3]))

    def test_growth(self):
        z = b.rand(32, 8)
        v = b.rand(8, 512)
        self.assertEqual(len(b.pack(z, v)) - len(b.pack(z[:-1], v)), 32)

    def test_heads(self):
        z = b.rand(32, 8)
        v = b.rand(8, 512)
        torch.testing.assert_close(b.decode(b.load(b.pack(z, v))).flatten(1), z @ v)
