from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "hyper"]], [22032] * 2
        )

    def test_init(self):
        t.manual_seed(1)
        a = Model("mirror")
        t.manual_seed(1)
        b = Model("hyper")
        for x, y in zip(a.parameters(), b.parameters()):
            t.testing.assert_close(x, y)

    def test_private(self):
        f = Model("private")
        self.assertEqual([a.shape[1] for a in f.a], widths)
