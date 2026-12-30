import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_inverse(self):
        x = b.rand(2, 8, 32)
        a = b.rand(2, 16)
        torch.testing.assert_close(b.rotate(b.rotate(x, a), -a), x)

    def test_fit(self):
        x = b.rand(2, 64, 32)
        y = b.rotate(x, b.rand(2, 16))
        torch.testing.assert_close(b.rotate(x, b.fit(x, y)), y)

    def test_ridge(self):
        x = b.rand(2, 256, 32)
        y = x + 1
        torch.testing.assert_close(
            b.translate(x, [b.ridge(x, y)]), y, atol=0.0001, rtol=0.0001
        )
