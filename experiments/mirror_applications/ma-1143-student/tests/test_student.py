from student import *
import unittest, inspect


class Tests(unittest.TestCase):
    def test_inputs(self):
        self.assertEqual(
            list(inspect.signature(Net("view").forward).parameters), ["h", "r"]
        )

    def test_size(self):
        self.assertEqual(
            len({codec(Net(m))[1] for m in ["context", "action", "view"]}), 1
        )

    def test_reload(self):
        h = t.randn(13, 8, 3)
        r = t.ones(13)
        net = Net("view")
        self.assertTrue(t.equal(net(h, r)[0], codec(net)[0](h, r)[0]))

    def test_teacher(self):
        self.assertIsNone(evaluate(2, None, 0.25, False)["bytes"])
