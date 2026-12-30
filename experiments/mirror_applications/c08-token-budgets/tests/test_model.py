import unittest
from run import *


class Tests(unittest.TestCase):
    def test_dispatch(self):
        f = make("rotate", 65)
        d = f.transformer.h[0].mlp
        counts = []
        for t in d.bank:
            t.register_forward_hook(lambda m, a, b: counts.append(len(b)))
        d(torch.randn(4, 32, 16))
        self.assertEqual(sum(counts), 128)

    def test_sharing(self):
        f = make("rotate", 65)
        self.assertIs(f.transformer.h[0].mlp.bank, f.transformer.h[1].mlp.bank)

    def test_bytes(self):
        def size(m):
            return len(serialize(make(m, 65), m, list(range(65)), True))

        self.assertEqual(size("rotate"), size("gain"))
        self.assertEqual(size("rotate") - size("tie"), 32)

    def test_fixed(self):
        d = make("fixedgain", 78).transformer.h[0].mlp
        d(torch.randn(2, 32, 16))
        self.assertTrue(torch.equal(d.route, torch.arange(64) % 2))
        self.assertFalse(hasattr(d, "router"))
