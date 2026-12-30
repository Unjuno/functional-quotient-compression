from run import *
import unittest


class Test(unittest.TestCase):
    def test_index(self):
        f = make("wide", 65)
        base = serialize(f, "wide", list(range(65)), True)
        raw = packet(
            "wideangles",
            base,
            [torch.full((32,), v).numpy().tobytes() for v in (0.0, 0.5, 1.0)],
        )
        for d in range(3):
            g = unpack(raw, d)
            self.assertTrue((g.transformer.h[1].mlp.angles == d * 0.5).all())
            self.assertIs(g.transformer.h[0].mlp.bank, g.transformer.h[1].mlp.bank)
        with self.assertRaises(AssertionError):
            unpack(raw[:-1], 0)

    def test_shared(self):
        base = serialize(make("wide", 65), "wide", list(range(65)), True)
        for m in [
            "wideangles",
            "widepair",
            "widebias",
            "widerand",
            "wideprex",
            "widepost",
        ]:
            f, models = coupled(base, m, 65)
            for g in models:
                for k, v in f.named_parameters():
                    self.assertIs(v, dict(g.named_parameters())[k])
                self.assertIs(g.lm_head.weight, g.transformer.wte.weight)
            self.assertEqual(
                sum(a.numel() for a in models.parameters())
                - sum(a.numel() for a in f.parameters()),
                96,
            )

    def test_random(self):
        self.assertEqual(int(swaps(42, 99).sum()), 99)
        self.assertTrue(torch.equal(swaps(42, 99), swaps(42, 99)))
        self.assertFalse(torch.equal(swaps(42, 99), swaps(43, 99)))

    def test_location(self):
        x = torch.randn(4, 16)
        for m in ["wideprex", "widepost"]:
            f = make(m, 65).transformer.h[0].mlp
            v = torch.arange(16).float()
            f.shift.data.copy_(v.view(2, 8))
            torch.testing.assert_close(
                f(x), f.bank(x + v) if m == "wideprex" else f.bank(x) + v
            )

    def test_codec(self):
        for m, c in [("widepair", 1.0), ("wideprex", 0.0)]:
            for bits in [2, 4, 8]:
                x = torch.linspace(-0.5, 0.5, 32) + c
                part = encode(x.numpy().tobytes(), m, bits)
                self.assertEqual(len(part), 4 + 4 * bits)
                y = torch.frombuffer(
                    bytearray(decode(part, m, bits)), dtype=torch.float32
                )
                self.assertLessEqual(
                    float((x - y).abs().max()), 0.25001 / (2 ** (bits - 1) - 1)
                )

    def test_one_code(self):
        base = serialize(make("wide", 65), "wide", list(range(65)), True)
        p = encode(torch.ones(32).numpy().tobytes(), "wideprex", 4)
        raw = packet("wideprex@4", base, [p])
        for d in range(3):
            self.assertTrue((unpack(raw, d).transformer.h[0].mlp.shift == 1).all())
