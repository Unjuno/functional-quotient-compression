import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_limits(self):
        loss = {w: 1 / w for w in bench.widths}
        pool = bench.prune(loss)
        self.assertEqual(len(pool), 4)
        self.assertTrue(
            all(w <= b for w, b in zip(bench.choose(pool, loss), bench.widths))
        )

    def test_compact(self):
        p = (
            torch.randn(12, 32),
            torch.randn(32, 12),
            {w: torch.ones(w) for w in bench.widths},
        )
        raw = bench.pack(p, bench.even, [4] * 8)
        self.assertEqual(len(raw), 140 + 4 * (768 + sum(bench.even)))
        self.assertEqual(list(bench.load(raw)[0][2]), bench.even)

    def test_dominated(self):
        self.assertEqual(
            bench.choose(bench.widths, {w: w for w in bench.widths}), [4] * 8
        )
