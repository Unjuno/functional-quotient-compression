import unittest
from train import rotate, export, load, t


class Test(unittest.TestCase):
    def test_rot(self):
        from train import correct

        g = t.eye(4)[:2]
        d = t.tensor([-2.0, 1.0, 3.0, 4.0])
        t.testing.assert_close(correct(d, g, True), t.tensor([0.0, 0.0, 3.0, 4.0]))
        self.assertAlmostEqual(float(g.mean(0) @ correct(d, g, False)), 0.0)
        x = t.randn(32, 32)
        a = t.randn(32, 16)
        t.testing.assert_close(
            rotate(x, a), t.stack([rotate(u, v) for u, v in zip(x, a)])
        )
        x = t.randn(4, 32)
        a = t.randn(16)
        t.testing.assert_close(rotate(rotate(x, a), -a), x)

    def test_size(self):
        self.assertEqual(len(export("mirror", t.eye(32), [t.zeros(16)] * 4, 1)), 4480)

    def test_task(self):
        f = load(export("gain", t.eye(32), [t.zeros(32), t.ones(32)], 1))
        t.testing.assert_close(f(1, t.eye(32)), 2 * t.eye(32))
