import unittest
from session import Net, candidates, np, t


class Check(unittest.TestCase):
    def test_negatives(self):
        a = candidates(np.arange(100), 130, np.random.default_rng(1077))
        for r in a:
            self.assertEqual(len(r.unique()), 100)

    def test_id(self):
        net = Net("mirror", 100)
        x = t.randint(0, 100, (12, 9))
        c = t.randint(0, 100, (12, 20))
        y = net(x, c)
        x[:, 0] += 1
        self.assertTrue(t.equal(y, net(x, c)))

    def test_rotation(self):
        net = Net("mirror", 32)
        x = t.randint(0, 32, (12, 9))
        c = t.arange(32).repeat(12, 1)
        net.tab.weight.data.copy_(t.eye(32))
        y = net(x, c)
        net.code.data.normal_()
        t.testing.assert_close(y.norm(dim=1), net(x, c).norm(dim=1))
