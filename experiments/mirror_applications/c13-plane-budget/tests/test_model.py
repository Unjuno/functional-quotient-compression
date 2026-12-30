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

    def test_dense(self):
        for m in ("wide", "widegain", "widerotate"):
            torch.manual_seed(121)
            f = make(m, 65).eval()
            raw = serialize(f, m, list(range(65)), True)
            g = restore(raw)
            self.assertIs(g.transformer.h[0].mlp.bank, g.transformer.h[1].mlp.bank)
            x = torch.randn(4, 32, 16)
            y = g.transformer.h[0].mlp(x)
            self.assertTrue(torch.equal(y, g.transformer.h[0].mlp.bank(x)))
            self.assertEqual(raw, serialize(g, m, list(range(65)), True))

    def test_paired(self):
        a, b, c = [samples(s, True) for s in (41, 42, 41)]
        self.assertTrue(torch.equal(a[-1], c[-1]))
        self.assertFalse(torch.equal(a[-1], b[-1]))
        self.assertTrue(torch.equal(a[-2], c[-2]))

    def test_all_planes(self):
        x = torch.arange(16, dtype=torch.float64).reshape(1, 1, 16)
        t = torch.tensor(0.4, dtype=x.dtype)
        y = distributed(x, t)
        torch.testing.assert_close(distributed(y, -t), x)
        torch.testing.assert_close(x.norm(), y.norm())
        for a, b in zip(x.split(2, -1), y.split(2, -1)):
            torch.testing.assert_close(rotate(a, t), b)
            self.assertFalse(torch.equal(a, b))

    def test_independent(self):
        x = torch.randn(3, 16)
        t = torch.linspace(-0.3, 0.8, 8)
        expected = torch.cat([rotate(z, v) for z, v in zip(x.split(2, -1), t)], -1)
        torch.testing.assert_close(distributed(x, t), expected)
        for m in ("widepair", "wideangles"):
            f = make(m, 65)
            raw = serialize(f, m, list(range(65)), True)
            base = serialize(make("wide", 65), "wide", list(range(65)), True)
            self.assertEqual(len(raw) - len(base), 128)
