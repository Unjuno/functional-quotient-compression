from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_norm(self):
        t.testing.assert_close(angles(t.randn(5, 4)).norm(dim=1), t.full((5,), 2.0))

    def test_bytes(self):
        self.assertEqual(
            [len(Model(m, 0).dump()) for m in ["mirror", "direct"]], [1808, 2336]
        )

    def test_replay(self):
        c = t.randn(2, 8)
        x = t.randn(2, 8, 16)
        for m in ["direct", "mirror", "rank"]:
            f = Model(m, 7)
            t.testing.assert_close(f(c, x), load(f.dump())(c, x))
