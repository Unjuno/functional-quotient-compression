from fallback import *
import unittest


class Test(unittest.TestCase):
    def test_gate(self):
        h = t.zeros(3, 8, 3)
        h[:, -1, 1] = t.tensor([0.25, -0.251, 0.251])
        self.assertEqual(gate(h).tolist(), [False, True, True])

    def test_silent(self):
        net = Policy("view")
        net.coef.fill_(2)
        h = t.zeros(7, 8, 3)
        r = t.ones(7)
        with t.no_grad():
            self.assertTrue(t.equal(net(h, r)[0], net.net(h, r)[0]))

    def test_cost(self):
        self.assertEqual(codec(Policy("view"))[1] - codec(Policy("base"))[1], 16)

    def test_no_target(self):
        self.assertEqual(
            list(design(t.zeros(3, 8, 3), t.ones(3), t.zeros(3), True).shape), [3, 25]
        )
