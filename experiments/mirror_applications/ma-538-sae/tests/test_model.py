import unittest, bench, torch


class Tests(unittest.TestCase):
    def setUp(self):
        self.k = torch.eye(32)
        self.args = (
            self.k,
            torch.randn(48, 32),
            torch.rand(32, 48).topk(3).indices,
            torch.randn(32, 3),
        )

    def f(self, m, q):
        return bench.predict(q, bench.load(bench.pack(m, *self.args)))

    def test_exact(self):
        torch.testing.assert_close(
            self.f("mirror", self.k)[0], self.f("direct", self.k)[0], rtol=0, atol=0
        )

    def test_null(self):
        self.assertFalse(self.f("mirror", -self.k)[1].any())

    def test_size(self):
        self.assertEqual(len(bench.pack("mirror", *self.args)), 128 + 4096 + 6144 + 480)
