from run import *
import unittest


class Test(unittest.TestCase):
    def test_index(self):
        f = make("wide", 65)
        base = serialize(f, "wide", list(range(65)), True)
        raw = packet(
            "wideangles",
            base,
            [torch.full((32,), v).numpy().tobytes() for v in (0.0, 0.5)],
        )
        for d in range(2):
            g = unpack(raw, d)
            self.assertTrue((g.transformer.h[1].mlp.angles == d * 0.5).all())
            self.assertIs(g.transformer.h[0].mlp.bank, g.transformer.h[1].mlp.bank)
        with self.assertRaises(AssertionError):
            unpack(raw[:-1], 0)
