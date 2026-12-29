from bench import *
import unittest


class Test(unittest.TestCase):
    def test_size(self):
        self.assertEqual(
            [
                len(Model(m, t.zeros(256, 4)).dump())
                for m in ["mirror", "gain", "private"]
            ],
            [4736, 4736, 12672],
        )

    def test_split(self):
        for ids in t.arange(256).split([192, 64]):
            self.assertEqual(t.bincount(ids % 8).tolist(), [len(ids) // 8] * 8)

    def test_norm(self):
        x = t.randn(256, 16)
        t.testing.assert_close(x.norm(dim=1), rotate(x, t.randn(256, 8)).norm(dim=1))
