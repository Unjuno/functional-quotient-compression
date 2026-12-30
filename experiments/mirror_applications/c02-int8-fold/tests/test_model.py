import unittest
from run import *


class Tests(unittest.TestCase):
    def test_fold(self):
        f = make("rotate", 65).requires_grad_(False)
        for b in f.transformer.h:
            b.mlp.theta.uniform_(-1, 1)
        x = torch.randint(65, (4, 32))
        torch.testing.assert_close(f(x)[0], fold(f)(x)[0])

    def test_reload(self):
        f = make("tie", 65)
        a = serialize(f, "tie", list(range(65)), False)
        self.assertEqual(serialize(restore(a), "tie", list(range(65)), False), a)

    def test_shared(self):
        f = restore(serialize(make("rotate", 65), "rotate", list(range(65)), True))
        self.assertIs(f.transformer.h[0].mlp.f, f.transformer.h[1].mlp.f)
