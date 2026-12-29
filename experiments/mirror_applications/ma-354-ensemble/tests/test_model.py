from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(len(pack("four", t.ones(16, 5), t.ones(8, 16))), 704)

    def test_subset(self):
        x, w, f = t.randn(30, 16), t.randn(16, 5), t.randn(8, 16)
        p, n = forward(x, "mirror", w, f, 3, 354)
        self.assertEqual(n, 4)
        a = views(x, w, f)
        selected = (a[:, 0] - a[:, 1]).square().sum(1).argsort()[-10:]
        want = a[:, :2].mean(1)
        want[selected] = a[selected].mean(1)
        t.testing.assert_close(p, want)

    def test_calibration(self):
        p = t.randn(60, 5).softmax(-1)
        self.assertEqual(metrics(p, p)["ece"], 0)
