import unittest, torch, bench


class Tests(unittest.TestCase):
    def setUp(self):
        self.n = bench.GPT(bench.GPTConfig(**bench.cfg)).eval()

    def test_match(self):
        p = bench.init("mirror")
        p[-1].normal_()
        x = torch.arange(8)
        args = self.n, x, x, x + 16
        torch.testing.assert_close(
            bench.predict(*args, "mirror", p),
            bench.predict(*args, "separate", p + [p[0].clone()]),
        )

    def test_bytes(self):
        def size(m):
            return len(bench.pack(self.n, m, bench.init(m)))

        self.assertEqual(size("separate") - size("mirror"), 128)

    def test_private(self):
        p = bench.init("private")
        torch.testing.assert_close(p, bench.load(bench.pack(self.n, "private", p))[2])
