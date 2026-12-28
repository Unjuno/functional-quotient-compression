from wheel import *
import unittest


class Tests(unittest.TestCase):
    def test_split(self):
        self.assertFalse((train[:, None] == test).all(2).any())

    def test_no_slip(self):
        v, w, h, d, ph, r = init(3)
        a, b, _ = step(v, w, h, d, ph, test, 0, w)
        self.assertTrue(t.equal(a, b))

    def test_delay(self):
        v, w, h, d, ph, r = init(3)
        a, b, next_h = step(v, w, h, ~(d & False), ph, test, 0, r)
        self.assertTrue(t.equal(b, w) and t.equal(next_h[:, -1, 2], r))

    def test_reload(self):
        x = samples()[:16]
        for m in ["view", "contrast", "joint", "fixed", "feedback", "rma"]:
            net = Net(m)
            out, _, _ = codec(net)
            self.assertTrue(t.equal(net(x, t.ones(16))[0], out(x, t.ones(16))[0]))
