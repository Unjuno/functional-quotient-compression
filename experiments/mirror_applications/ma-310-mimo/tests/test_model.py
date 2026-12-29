from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "gain", "full"]],
            [6784, 6784, 12416],
        )

    def test_tied(self):
        y = Model("tied")(t.randn(4, 8, 8))
        t.testing.assert_close(y[0], y[3])

    def test_shape(self):
        self.assertEqual(Model("full")(t.randn(4, 64, 8)).shape, (4, 64, 8))
