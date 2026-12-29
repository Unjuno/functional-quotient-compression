from bench import *
import unittest


class Tests(unittest.TestCase):
    def test_integer(self):
        x = t.randint(-127, 128, (64, 64), dtype=t.int8)
        self.assertTrue(t.equal(t._int_mm(x, x), x.int() @ x.int()))

    def test_norm(self):
        x = t.randn(4, 16, 64)
        for m, n in [("mirror", 64), ("oft", 32)]:
            t.testing.assert_close(
                view(x, t.randn(4, n), m).norm(dim=-1), x.norm(dim=-1)
            )

    def test_bytes(self):
        self.assertEqual(len(dump("mirror", t.eye(64), t.zeros(4, 64))), 5252)
