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

    def test_shared(self):
        base = serialize(make("wide", 65), "wide", list(range(65)), True)
        for m in ["wideangles", "widepair", "widebias", "widerand"]:
            f, models = coupled(base, m, 65)
            for g in models:
                for k, v in f.named_parameters():
                    self.assertIs(v, dict(g.named_parameters())[k])
                self.assertIs(g.lm_head.weight, g.transformer.wte.weight)
            self.assertEqual(
                sum(a.numel() for a in models.parameters())
                - sum(a.numel() for a in f.parameters()),
                64,
            )

    def test_random(self):
        self.assertEqual(int(swaps(42, 100).sum()), 50)
        self.assertTrue(torch.equal(swaps(42, 100), swaps(42, 100)))
        self.assertFalse(torch.equal(swaps(42, 100), swaps(43, 100)))
