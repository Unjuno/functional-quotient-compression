import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_single(self):
        b = bench.books()["mirror"]
        for f in torch.eye(7, dtype=torch.long):
            torch.testing.assert_close(bench.decode(b, b ^ f), torch.arange(8))

    def test_valid(self):
        for b in bench.books().values():
            torch.testing.assert_close(bench.decode(b, b), torch.arange(8))

    def test_size(self):
        n = bench.GPT(bench.GPTConfig(**bench.cfg))
        for b in bench.books().values():
            raw = bench.pack(n, torch.zeros(8, 24), b)
            self.assertEqual(
                len(raw),
                128 + sum(p.numel() * 4 for p in n.parameters()) + 768 + b.shape[1],
            )
