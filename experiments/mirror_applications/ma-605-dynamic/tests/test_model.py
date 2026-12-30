import unittest, bench, torch


class Tests(unittest.TestCase):
    def test_rank(self):
        a, b, c = bench.init("mirror")
        x, t = torch.randn(8, 16), torch.randn(8, 4)
        w = torch.randn(16, 16)
        torch.testing.assert_close(
            bench.forward("mirror", [a, b, c], w, x, t),
            (x[:, None] @ (w + a @ torch.diag_embed(t @ c) @ b)).squeeze(1),
        )

    def test_generated(self):
        x, t, w = torch.randn(8, 16), torch.randn(8, 4), torch.randn(16, 16)
        a, b = bench.init("static")
        torch.testing.assert_close(
            bench.forward("static", [a, b], w, x, t),
            bench.forward(
                "generated",
                [torch.zeros(4, 128), torch.cat([a.flatten(), b.flatten()])],
                w,
                x,
                t,
            ),
        )

    def test_reload(self):
        for m in bench.cost:
            p = bench.init(m)
            torch.testing.assert_close(
                bench.load(bench.pack(m, p, torch.eye(16)))[1], p
            )
