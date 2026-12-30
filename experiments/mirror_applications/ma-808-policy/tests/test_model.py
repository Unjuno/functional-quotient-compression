import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_zero(self):
        x = b.rand(10, 8)
        torch.testing.assert_close(b.act(x, x * 0, [torch.eye(8)] * 2, "mirror"), x)

    def test_cost(self):
        self.assertEqual(
            len(b.pack(b.rand(16, 5), b.rand(5, 8), b.rand(8))),
            len(b.pack(*[b.rand(8, 8)] * 2)),
        )

    def test_add(self):
        c = b.rand(4, 8)
        torch.testing.assert_close(b.act(c * 0, c, [torch.eye(8)] * 2, "add"), c.tanh())
