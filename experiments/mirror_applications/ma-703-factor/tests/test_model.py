import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_flip(self):
        x = b.rand(8, 8, 4, 32)
        a = b.unit(b.rand(8, 32))
        v = b.unit(b.rand(7, 32))
        torch.testing.assert_close(
            b.apply(x, [a, v], "mirror"), b.apply(x, [-a, v], "mirror")
        )

    def test_involution(self):
        x = b.rand(4, 32)
        v = b.unit(b.rand(32))
        torch.testing.assert_close(b.reflect(b.reflect(x, v), v), x)

    def test_anchor(self):
        x = b.rand(8, 8, 4, 32)
        a = b.unit(b.rand(8, 32))
        v = b.unit(b.rand(7, 32))
        torch.testing.assert_close(
            b.apply(x, [a, v], "product")[:, 0], b.reflect(x[:, 0], a)
        )
