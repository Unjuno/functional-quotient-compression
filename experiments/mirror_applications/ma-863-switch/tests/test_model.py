import unittest
from bench import *


class Tests(unittest.TestCase):
    def test_end(self):
        p = [rand(3, 128, 64)]
        self.assertTrue(torch.equal(get("mirror", p, 63), p[0][2]))

    def test_cache(self):
        p = [rand(3, 128, 64)]
        x = rand(4, 128)
        self.assertTrue(
            torch.equal(*[play("mirror", p, [1, 1, 2, 1], x, k) for k in (True, False)])
        )

    def test_chart(self):
        torch.testing.assert_close(
            chart(torch.linspace(0, 1, 64)).sum(1), torch.ones(64)
        )
