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

    def test_dispatch(self):
        table = torch.eye(3, dtype=torch.int8)
        x = torch.randint(0, 3, (4, 32))
        models = [make("wide", 3).eval() for _ in range(3)]
        y, ids = dispatch(models, table, torch.tensor([[2], [0], [2], [1]]), x, x)
        self.assertEqual(ids.tolist(), [2, 0, 2, 1])
        for i, d in enumerate(ids):
            torch.testing.assert_close(
                y[i], models[d](x[i : i + 1], x[i : i + 1])[0][0], atol=1e-6, rtol=1e-5
            )

    def test_identity(self):
        model = make("wide", 3).eval()
        x = torch.randint(0, 3, (4, 32))
        z, _ = calibrated(model, torch.eye(3, dtype=torch.int8), x, x, 0)
        torch.testing.assert_close(z, model(x)[0])

    def test_combined(self):
        models = [make("wide", 3).eval() for _ in range(3)]
        x = torch.randint(0, 3, (5, 32))
        table = torch.eye(3, dtype=torch.int8)
        y, ids = dispatch(models, table, x, x)
        bias, _ = correction(table, x)
        z, j = calibrated(models, table, x, x, 0.25)
        torch.testing.assert_close(z, y + 0.25 * bias)
        self.assertTrue(torch.equal(ids, j))

    def test_vector(self):
        for m in ("widepair", "wideprex"):
            base = serialize(make("wide", 5), "wide", list(range(5)), True)
            _, models = coupled(base, m, 5)
            with torch.no_grad():
                for g in models:
                    for k, p in g.named_parameters():
                        if k.endswith((".pair", ".shift")):
                            p.normal_()
                table = torch.eye(3, 5, dtype=torch.int8)
                x = torch.randint(0, 5, (4, 32))
                for prefix in [
                    torch.tensor([[1], [0], [2], [0]]),
                    torch.ones(4, 1, dtype=torch.long),
                ]:
                    a = forward((list(models), table, 0.25, False), prefix, x)
                    b = forward((vectorize(models), table, 0.25, True), prefix, x)
                    torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_output_only(self):
        table = torch.eye(3, dtype=torch.int8)
        model = make("wide", 3).eval()
        x = torch.zeros(3, 32, dtype=torch.long)
        labels = torch.arange(3)
        a = forward((model, table, 1.0, False), x, x)
        b = forward((model, table, 1.0, False), x, x, output=labels)
        torch.testing.assert_close(
            b - a, ((table.float() - table[0].float()) / 8)[:, None, :]
        )

    def test_features(self):
        data = [(torch.randint(0, 20, (5, 8, 33)), None, None) for _ in range(3)]
        raw = features(data, 20, 128)
        self.assertEqual(len(raw), 642)
        self.assertEqual(load_features(raw, 20).shape, (3, 400))

    def test_soft(self):
        table = torch.eye(3, dtype=torch.int8) * 8
        x = torch.zeros(3, 256, dtype=torch.long)
        torch.testing.assert_close(
            bias_for(table, x, None, 1)[0], correction(table, x)[0]
        )
        x = torch.arange(3).view(1, -1)
        torch.testing.assert_close(bias_for(table, x, None, 1)[0], torch.zeros(1, 1, 3))

    def test_confidence(self):
        table = torch.eye(3, dtype=torch.int8) * 8
        for x in [torch.arange(3).view(1, 3), torch.zeros(1, 256, dtype=torch.long)]:
            torch.testing.assert_close(
                bias_for(table, x, None, 1, True)[0], bias_for(table, x, None, 1)[0]
            )

    def test_pairs(self):
        a = list(matchings(list(range(6))))
        self.assertEqual(len(set(map(str, a))), 15)
        for pairs in a:
            self.assertEqual(sorted(i for pair in pairs for i in pair), list(range(6)))

    def test_q4(self):
        table = torch.tensor(
            [[-16, 14], [14, -16], [2, 2], [0, 0], [0, 0], [0, 0]], dtype=torch.int8
        )
        raw = pack4(table)
        self.assertEqual(len(raw), 6)
        torch.testing.assert_close(read4(raw, 2), table)

    def test_mixed(self):
        for n in (12, 118):
            table = torch.zeros((6, n), dtype=torch.int8)
            table[:, 0] = torch.tensor([-15, 15, 1, -1, 0, 0])
            table[:, -1] = torch.tensor([-8, 8, 4, -4, 0, 0])
            raw = packmix(table)
            self.assertEqual(len(raw), 3 * n)
            torch.testing.assert_close(readmix(raw, n), table)
            with self.assertRaises(AssertionError):
                readmix(raw[:-1], n)

    def test_exhaustive_distortion(self):
        import itertools

        for seed in range(3):
            torch.manual_seed(seed)
            t = torch.randint(-70, 0, (6, 8), dtype=torch.int8)
            w = torch.randint(1, 50, (8,))
            x = t.float() - t.float().mean(0)
            values = []
            for idx in itertools.combinations(range(8), 3):
                y = 4 * (x / 4).round().clamp(-4, 3)
                y[:, idx] = x[:, idx].round().clamp(-16, 15)
                values.append(distortion(t, y, w))
            self.assertEqual(min(values), distortion(t, readmix(packmix(t, w=w), 8), w))
