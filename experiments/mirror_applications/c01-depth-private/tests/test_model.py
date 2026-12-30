import unittest
from run import *


class Tests(unittest.TestCase):
    def test_inverse(self):
        a = torch.randn(8, 16)
        t = torch.tensor(0.8)
        torch.testing.assert_close(rotate(rotate(a, t), -t), a)

    def test_shared(self):
        f = make("both", 65)
        self.assertIs(f.transformer.h[0].mlp.f, f.transformer.h[1].mlp.f)

    def test_size(self):
        def size(m):
            return len(serialize(make(m, 65), m, list(range(65))))

        self.assertEqual(size("both") - size("tie"), 272)
