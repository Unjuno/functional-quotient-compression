from cart import *
import unittest


class Test(unittest.TestCase):
    def test_holdout(self):
        self.assertFalse((train[:, None] == worlds[::4]).all(2).any())

    def test_causal(self):
        net = Policy("view")
        v, h, d, ph, r = init(10)
        u = net(obs(v, h), r)
        step(v, h, u, worlds[0].expand(len(v), 2), d, ph, 0)
        self.assertTrue(t.equal(net(obs(v, h), r), u))

    def test_delay(self):
        v, h, d, ph, r = init(4)
        v1, a = step(
            v,
            h,
            t.ones(4),
            worlds[0].expand(len(v), 2),
            t.ones(4, dtype=t.bool),
            t.zeros(4),
            0,
        )
        self.assertTrue((v1 == 0).all())
        self.assertTrue((a[:, -1, 1] == 0.1).all())

    def test_actor(self):
        t.testing.assert_close(
            pretrain(),
            t.tensor([[2.0, 1.2], [1.0, 1.0], [1.0, -1.0]]),
            atol=0.0001,
            rtol=0,
        )
