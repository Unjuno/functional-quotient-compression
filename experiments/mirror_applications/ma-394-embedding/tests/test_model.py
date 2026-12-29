from bench import *
import unittest


class Test(unittest.TestCase):
    def test_sizes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "gain", "full"]],
            [4608, 4608, 8832],
        )

    def test_identity(self):
        x, y = Model("mirror").tables()
        t.testing.assert_close(x, y)

    def test_decode(self):
        f = Model("project")
        t.testing.assert_close(f(67), f()[67])
