import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_late(self):
        p = [rand(32, 32), rand(32, 32)]
        x = rand(5, 32)
        torch.testing.assert_close(
            apply("linear", p, x)[0][:-1], apply("late", p + [torch.eye(32)], x)[0][:-1]
        )

    def test_code(self):
        x = rand(5, 32)
        _, c = apply("mirror", [torch.eye(32)] * 2 + [rand(32, 4), rand(4, 32)], x)
        self.assertEqual(c.shape, (5, 4))

    def test_router(self):
        x = rand(5, 32)
        torch.testing.assert_close(signed(x)[:, 0], x[:, 0].abs())
