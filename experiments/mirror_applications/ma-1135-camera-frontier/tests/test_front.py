from front import *
import unittest


class Test(unittest.TestCase):
    def test_cost(self):
        self.assertEqual(codec(Net("full"), {})[1] - codec(Net("view"), {})[1], 96)

    def test_enroll(self):
        net = Net("view")
        old = {k: a.clone() for k, a in net.state_dict().items()}
        fit(net, (t.rand(30, 5), t.full((30,), 3), t.rand(30, 3)), 2, True, 42)
        for k, a in net.state_dict().items():
            if k != "code":
                self.assertTrue(t.equal(a, old[k]))
        self.assertTrue(t.equal(net.code[:3], old["code"][:3]))

    def test_local(self):
        x = t.zeros(1, 2, 32, 32, 3)
        x[0, 0, :8, :8] = 1
        f, _, _ = features("local", x, t.ones(1, 2), 0)
        self.assertTrue(t.equal(f[:, 5:], x[0, 0].reshape(-1, 3)))
