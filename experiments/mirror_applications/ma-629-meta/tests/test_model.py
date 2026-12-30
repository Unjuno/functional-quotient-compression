import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.w = torch.randn(2, 16)
        self.d = torch.randn(16, 16).half().float()

    def test_vq(self):
        _, z = bench.load(bench.pack("vq", self.w, self.d, [self.d]))
        torch.testing.assert_close(z, self.d)

    def test_private(self):
        z = self.d.clone()
        z[:, 15] += 0.1
        _, a = bench.load(bench.pack("mirror", self.w, z, [self.d]))
        torch.testing.assert_close(a, z, atol=0.001, rtol=0.001)

    def test_size(self):
        self.assertEqual(
            len(bench.pack("mirror", self.w, self.d, [self.d])), 256 + 512 + 88
        )
