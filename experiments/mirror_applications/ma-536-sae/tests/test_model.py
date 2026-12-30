import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_reload(self):
        for s, r in bench.sizes.values():
            p = bench.init(s, r)
            torch.testing.assert_close(bench.load(bench.pack(s, r, p)), p)

    def test_size(self):
        for s, r in bench.sizes.values():
            self.assertEqual(
                len(bench.pack(s, r, bench.init(s, r))), 128 + 4 * (33 * s + 200 * r)
            )

    def test_private(self):
        x = torch.randn(8, 16, 12)
        p = bench.init(8, 2)
        y = bench.forward(x, p)
        p[-1][3].zero_()
        changed = (y != bench.forward(x, p)).any((1, 2))
        self.assertEqual(changed.nonzero().flatten().tolist(), [3])
