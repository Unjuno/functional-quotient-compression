from bench import *
import unittest


class Test(unittest.TestCase):
    def test_table(self):
        x = t.randn(5, 8)
        a, b = Model("mirror"), Model("table")
        b.net.load_state_dict(a.net.state_dict())
        t.testing.assert_close(a(x), load(b.dump())(x))

    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "table", "full"]],
            [560, 576, 1856],
        )

    def test_joint(self):
        y = t.arange(4)[None, :, None].expand(1, 4, 3)
        z = metrics(nn.functional.one_hot(y, 4).float() * 100, y)
        self.assertAlmostEqual(z["nll"], 1.38629436, 5)
        self.assertEqual(z["coverage"], 1)
