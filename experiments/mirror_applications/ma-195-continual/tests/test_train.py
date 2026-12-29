import unittest
from train import rotate, export, load, t


class Test(unittest.TestCase):
    def test_rot(self):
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
        from train import compress

        for m in ("merge", "prune", "older"):
            ps, r = compress([t.full((16,), v) for v in (0.0, 1.0, 0.06, 2.0)], m)
            self.assertEqual(r[0], r[2])
            self.assertEqual(len(ps), 3)
        h = load(export("gain", t.eye(32), [t.zeros(32), t.ones(32)], 1, [0, 1, 0]))
        t.testing.assert_close(h(2, t.eye(32)), t.eye(32))
        f = load(export("gain", t.eye(32), [t.zeros(32), t.ones(32)], 1))
        t.testing.assert_close(f(1, t.eye(32)), 2 * t.eye(32))
