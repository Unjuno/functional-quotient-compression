import unittest
import numpy as np
from assess import gate, bootstrap, aggregate, SEEDS, QUALITY
from settings import NAMES
from readout import miou


class Outcome(unittest.TestCase):
    def test_resample(self):
        rng = np.random.default_rng(108004)
        cms = rng.integers(0, 999, (3, 9, 7, 7))
        draws = rng.integers(0, 9, (100, 9))
        ref = np.array([miou(cms[:, row].sum(1)).mean() for row in draws])
        np.testing.assert_allclose(bootstrap(cms, draws), ref, atol=1e-14, rtol=0)

    def example(self):
        facts = {"tiles": 110, "class_support": [30] * 7}
        panels = {"test": {"facts": facts, "valid_per_scene": [15] * 9}}
        rows = []
        matrices = {}
        for sensor in "LS":
            panel = "test-" + sensor
            matrices[panel] = {}
            for k in NAMES:
                matrices[panel][k] = []
                for seed in SEEDS:
                    cm = np.eye(7, dtype=int) * 90 + 5
                    if k != "mirror":
                        cm += 4
                    m = float(miou(cm))
                    rows.append(
                        dict(
                            panel=panel,
                            method=k,
                            miou=m,
                            pixel_acc=m,
                            token_miou=m,
                            seed=seed,
                            bytes=400 if k in QUALITY else 300,
                            gen_ms=20.0,
                            batch_ms=400.0,
                        )
                    )
                    matrices[panel][k].append([cm.tolist()] * 9)
        metrics = aggregate(rows, matrices)
        return panels, metrics, rows

    def test_timing_scopes(self):
        panels, metrics, rows = self.example()
        self.assertEqual(gate(panels, metrics, rows)["decision"], "PASS")
        for r in rows:
            if r["method"] == "mirror" and r["panel"] == "test-S":
                r["batch_ms"] = 461.0
        self.assertEqual(gate(panels, metrics, rows)["decision"], "PROMISING")
        metrics["test-L"]["metrics"]["reverse"]["mirror_delta"] = 0.001
        self.assertEqual(gate(panels, metrics, rows)["decision"], "FAIL")
        metrics["test-S"]["metrics"]["native"]["miou"] = 0.14
        self.assertEqual(gate(panels, metrics, rows)["decision"], "NOT ESTABLISHED")

    def test_support_precedes_missed_gate(self):
        data, metrics, rows = self.example()
        data["test"]["valid_per_scene"] = [0, 0] + [1] * 7
        metrics["test-L"]["metrics"]["rank8"]["mirror_delta"] = -1.0
        self.assertEqual(gate(data, metrics, rows)["decision"], "NOT ESTABLISHED")

    def test_reversal_held_fixed(self):
        from features80 import head_key

        self.assertEqual(head_key("reverse"), "mirror")
        self.assertEqual(head_key("compiled"), "native")
        self.assertEqual(head_key("gate"), "gate")


if __name__ == "__main__":
    unittest.main()
