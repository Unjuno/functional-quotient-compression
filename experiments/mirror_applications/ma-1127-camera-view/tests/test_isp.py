from isp import Model, metrics, t, pairs
import unittest


class Tests(unittest.TestCase):
    def test_identity(self):
        x = t.rand(5, 4)
        for m in ["view", "gain", "add"]:
            net = Model(m, 4)
            t.testing.assert_close(net(x, 0), net.last(net.first(x).tanh()).sigmoid())

    def test_joint(self):
        a = t.rand(5, 2, 32, 32, 3)
        x, y = pairs(a)
        self.assertTrue(t.equal(x[..., 0:3], y.flip(1)))
        self.assertEqual(metrics(a, a)[2:], [1.0, 1.0])

    def test_code(self):
        net = Model("view", 4)
        net(t.rand(5, 4), 2).sum().backward()
        self.assertTrue(net.code.grad[2].abs().sum() > 0)
        self.assertTrue(net.code.grad[[0, 1, 3]].abs().sum() == 0)
