from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_bytes(self):
        self.assertEqual(
            [len(Model(m).dump()) for m in ["mirror", "rank", "boft", "full"]],
            [3456, 3456, 3456, 8576],
        )

    def test_init(self):
        h = t.randn(4, 16)
        for m in ["mirror", "rank", "boft"]:
            t.testing.assert_close(Model(m).transform(h, t.arange(4)), h)

    def test_shuffle(self):
        f = Model("mirror")
        h = t.randn(4, 16)
        with t.no_grad():
            f.a.copy_(t.eye(2).flatten().repeat(8))
        t.testing.assert_close(
            f.transform(h, t.arange(4)),
            h + h.reshape(4, 8, 2).transpose(1, 2).flatten(1),
        )
