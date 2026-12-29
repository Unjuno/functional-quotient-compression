from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_prefix(self):
        x = t.eye(4)[None]
        self.assertEqual(
            accepted(x, x[:, [0, 1, 3, 2]]), dict(prefix=2.0, distinct=2, bigrams=1)
        )

    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "batch", "full"]],
            [1408, 1664, 4224],
        )

    def test_batch(self):
        f = Model("batch")
        with t.no_grad():
            f.a.normal_()
        t.testing.assert_close(
            f.weights(), f.w * (1 + f.a[:, :16, None]) * (1 + f.a[:, None, 16:])
        )
