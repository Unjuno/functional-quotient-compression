from recur import *
import unittest


class Tests(unittest.TestCase):
    def test_identity(self):
        h = t.randn(7, 12)
        for m in ["view", "film", "gain"]:
            net = Net(m)
            t.testing.assert_close(net.read(h), net.head(h).flatten().clip(-4, 4))

    def test_causal(self):
        net = Net("view")
        x = t.rand(8, 2, 4)
        y = net.gru(x)[0]
        x[4:] = 0
        t.testing.assert_close(net.gru(x)[0][:4], y[:4])

    def test_cost(self):
        self.assertEqual(len({codec(Net(m))[1] for m in ["view", "film", "gain"]}), 1)

    def test_frozen(self):
        net = Net("implicit")
        out = adapt(1, "view", net, t.randn(100, 12), t.rand(100))
        for k, a in net.state_dict().items():
            self.assertTrue(t.equal(out.state_dict()[k], a))
