"""Exercise the full validation path with small artificial data before accessing audit imagery."""

from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch
import unittest

import torch

import eval_ch
import check_ch
from decoders import heads
from clocks_ch import cost, head
from physical import distinct
from study import NAMES, SENSORS, dump


def fixture(root, n, kind):
    values = torch.randint(0, 300, (n, 64, 7))
    scene = torch.arange(n) % 8
    gen = {
        s: {
            t: dump(root / (kind + s + t + ".st"), {"x": torch.randn(n, 64, 5)})
            | dict(patch_rel=0.0, feature_rel=0.0)
            for t in distinct(s, "audit")
        }
        for s in SENSORS
    }
    return dict(features=gen, truth=dump(root / (kind + ".st"), dict(y=values, scene=scene)))


class Replay(unittest.TestCase):
    def test_synthetic_replay(self):
        torch.manual_seed(108101)
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            tr = fixture(root, 12, "train")
            common = dump(root / "fake.st", dict(w=torch.ones(2)))
            with patch("builtins.print"):
                dev = heads(dict(training=tr, trunk=common, opened=False), dest=root, cache=root)
            dev["generators"] = {t: common for t in NAMES}
            events = {name: fixture(root, 8, name) for name in ("test", "fit")}
            timers = {
                s: {
                    mode: {k: dict(median_ms=1.0, p95_ms=1.0, ips=4000.0) for k in NAMES}
                    for mode in ("gen", "batch", "head")
                }
                for s in SENSORS
            }
            for sensor in SENSORS:
                timers[sensor]["mac"] = {k: cost(k, sensor) for k in NAMES}
            with (
                patch.object(eval_ch, "WORK", root),
                patch.object(eval_ch, "head", lambda d, t, s: head(d, t, s, root)),
            ):
                rows, matrices = eval_ch.tables(dev, events, timers)
            (root / "RESULTS_CORE.csv").write_text(eval_ch.as_csv(rows))
            with (
                patch.object(check_ch, "HOME", root),
                patch.object(check_ch, "WORK", root),
                patch.object(check_ch, "DEST", root),
            ):
                checks = check_ch.replay(dev, events, matrices)
            self.assertEqual(checks["rows"], 310)
            self.assertTrue(
                all(len(m) == (16 if k.startswith("test") else 15) for k, m in matrices.items())
            )
            for r in rows:
                if r["method"] == "compiled":
                    shared = next(
                        a
                        for a in rows
                        if a["panel"] == r["panel"]
                        and a["method"] == "shared"
                        and a["seed"] == r["seed"]
                    )
                    self.assertEqual(r["miou"], shared["miou"])


if __name__ == "__main__":
    unittest.main()
