from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "free", "full"]],
            [1392, 1472, 6272],
        )

    def test_tied(self):
        w = Model("tied").weights()
        t.testing.assert_close(w[0], w[1])

    def test_identity(self):
        t.manual_seed(1)
        a = Model("mirror")
        t.manual_seed(1)
        b = Model("add")
        t.testing.assert_close(a.weights(), b.weights())
