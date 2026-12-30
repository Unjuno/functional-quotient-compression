import unittest, bench as b, torch


class Check(unittest.TestCase):
    def test_inverse(self):
        x = b.rand(24, 8, 32)
        a = b.rand(24, 16)
        torch.testing.assert_close(b.rotate(b.rotate(x, a), -a), x)

    def test_matrix(self):
        x = b.rand(24, 8, 32)
        a = b.rand(24, 16)
        torch.testing.assert_close(b.rotate(x, a), x @ b.rotate(torch.eye(32)[None], a))

    def test_gauge(self):
        x = b.rand(24, 8, 32)
        torch.testing.assert_close(
            b.apply(x, [torch.eye(32), b.rand(24, 16)], "gauge"), x.tanh()
        )
