from budget import *
import unittest


class Test(unittest.TestCase):
    def test_order(self):
        net = Policy("rma")
        c = Controller(net, 1, 8)
        v, h, d, ph, r = init(8)
        for k in range(20):
            u = c.action(v, r)
            t.testing.assert_close(u, net(obs(v, h), r))
            a, h = step(v, h, u, train[0].expand(8, 2), d, ph, k)
            c.observe(a - v, u)
            v = a

    def test_count(self):
        c = Controller(Policy("rma"), 4, 2)
        x = t.ones(2)
        for k in range(256):
            c.action(x, x)
            c.observe(x, x)
        self.assertEqual(c.updates, 64)

    def test_reload(self):
        net = Policy("id")
        self.assertNotEqual(codec(net, 1)[2], codec(net, 4)[2])
