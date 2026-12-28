from isp import t, Model, split
import unittest


class Tests(unittest.TestCase):
    def test_zero(self):
        net = Model("view", 0)
        net.disable = True
        x = t.rand(10, 4)
        i = t.tensor([[256.0, 1 / 128]])
        h = net.first(x) + net.bias(net.enc(t.zeros_like(i)))
        t.testing.assert_close(net(x, i), net.last(h.tanh()).sigmoid())

    def test_time(self):
        e = {
            "train": t.tensor([[200.0, 0.01]]),
            "SM-G935F": t.tensor([[64.0, 0.01], [64.0, 0.02]]),
        }
        f = {k: t.zeros(len(v), 2, 32, 32, 3) for k, v in e.items()}
        self.assertEqual(len(split(True, e, f)[-1]), 1)

    def test_budget(self):
        self.assertEqual(
            len(
                {
                    sum(p.numel() for p in Model(m, 0).parameters())
                    for m in ["gain", "add", "view"]
                }
            ),
            1,
        )

    def test_exact_iso(self):
        from fetch import records, root
        from pathlib import Path

        for row in records(True):
            if row[0] == "SM-G935F":
                self.assertIn(
                    "iso_sensitivity: 64",
                    (root / Path(row[-1]).parent / "extra.yml")
                    .read_text()
                    .splitlines(),
                )
