import unittest
from train import rotate, export, load, t


class Test(unittest.TestCase):
    def test_rot(self):
        from train import pull

        q = t.linalg.qr(t.randn(16, 16)).Q
        g = t.randn(16)
        h = t.rand(16) + 0.2
        t.testing.assert_close(pull(g, h, q, True), g / h)
        from train import metric

        t.testing.assert_close(metric(t.eye(32), t.eye(32)), t.full((16,), 1 / 256))
        from train import project

        a = t.randn(16, requires_grad=True)
        b = t.randn(32, 32)
        x = t.randn(64, 32)
        y = t.randn_like(x)
        (rotate(x @ b, a) - y).square().mean().backward()
        t.testing.assert_close(a.grad, project(b, a.detach(), x, y))
        x = t.randn(4, 32)
        a = t.randn(16)
        t.testing.assert_close(rotate(rotate(x, a), -a), x)

    def test_size(self):
        self.assertEqual(len(export("mirror", t.eye(32), [t.zeros(16)] * 4, 1)), 4480)

    def test_task(self):
        f = load(export("gain", t.eye(32), [t.zeros(32), t.ones(32)], 1))
        t.testing.assert_close(f(1, t.eye(32)), 2 * t.eye(32))
