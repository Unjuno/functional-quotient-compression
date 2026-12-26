from unittest import TestCase

import frontier as f


def row(b=10, x=0.5, y=0.5, m=100, g=6, t=50, closed=False):
    return {
        "a": x,
        "b": y,
        "bytes": b,
        "mac": m,
        "gen_a": g,
        "gen_b": g,
        "batch_a": t,
        "batch_b": t,
        "closed": closed,
    }


class Dominance(TestCase):
    def test_tie_and_strict(self):
        for mode in f.MODES:
            self.assertFalse(f.dominance(row(), row(), mode))
            self.assertTrue(f.dominance(row(b=9), row(), mode))
            self.assertTrue(f.dominance(row(y=0.55), row(), mode))
            self.assertFalse(f.dominance(row(x=0.9, y=0.49), row(), mode))

    def test_scope(self):
        db = {"compiled": row(b=5, t=40, closed=True), "base": row()}
        self.assertEqual(f.front(db, "all", False), {"compiled": [], "base": ["compiled"]})
        self.assertEqual(f.front(db, "all", True), {"base": []})

    def test_separate_costs(self):
        self.assertTrue(f.dominance(row(b=8, m=250, g=7), row(), "bytes"))
        self.assertFalse(f.dominance(row(b=8, m=250), row(), "mac"))
        self.assertTrue(f.dominance(row(b=8, m=250), row(), "batch"))
        self.assertFalse(f.dominance(row(b=8, g=7), row(), "gen"))
        self.assertFalse(f.dominance(row(b=8, t=52), row(), "batch"))
        self.assertFalse(f.dominance(row(b=8, t=52), row(), "all"))

    def test_prior_cases(self):
        am2 = f.collect("matched")
        am4 = f.collect("mean")
        ur = f.collect("urban")
        self.assertIn("ls_map", am2["dominators"]["mac-dynamic"]["mirror"])
        self.assertIn("free_dc", am4["dominators"]["mac-dynamic"]["mirror_dc"])
        self.assertNotIn("free", ur["dominators"]["bytes-any"]["mirror"])
        self.assertEqual(ur["points"]["free"]["bytes"] - ur["points"]["mirror"]["bytes"], 21600)
        self.assertNotIn("reverse", ur["points"])
        self.assertEqual(ur["scores_used"], 60)
        self.assertEqual(am4["points"]["rank8_dc"]["bytes"], 350017734)

    def test_reference_is_not_forced_on_front(self):
        am2 = f.collect("matched")
        self.assertIn("compiled", am2["dominators"]["bytes-any"]["native"])
        self.assertEqual(am2["points"]["native"]["worst_delta"], 0)
        for point in am2["points"].values():
            self.assertTrue(point["label"])
            self.assertEqual(point["n"], 3)
            self.assertLess(point["stem"], point["bytes"])

    def test_crossed_study_inputs(self):
        area = f.collect("chesapeake")
        self.assertEqual(area["scores_used"], 13 * 2 * 5)
        self.assertTrue({"constant_S", "half_flip", "half_mix"} <= area["points"].keys())
        self.assertFalse(area["points"].keys() & f.EXCLUDE)
        points = area["points"]
        self.assertEqual(points["shared"]["a"], points["compiled"]["a"])
        self.assertEqual(points["shared"]["b"], points["compiled"]["b"])
        self.assertLess(points["shared"]["bytes"], points["private"]["bytes"])
        self.assertGreater(points["mean"]["mac"], points["private"]["mac"])

    def test_all_dominance_sets(self):
        # Direct comparisons, independent of the builder's transformed cost vector.
        for panel in f.PANELS:
            data = f.collect(panel)
            for key, grouped in data["dominators"].items():
                mode, scope = key.split("-")
                methods = {
                    k: r for k, r in data["points"].items() if scope == "any" or k != "compiled"
                }
                self.assertEqual(grouped.keys(), methods.keys())
                fields = ["bytes"]
                if mode in {"mac", "all"}:
                    fields.append("mac")
                if mode in {"gen", "all"}:
                    fields.extend(["gen_a", "gen_b"])
                if mode in {"batch", "all"}:
                    fields.extend(["batch_a", "batch_b"])
                for item, target in methods.items():
                    better = []
                    for name, other in methods.items():
                        if min(other[s] - target[s] for s in ("a", "b")) < 0:
                            continue
                        if any(other[s] > target[s] for s in fields):
                            continue
                        if any(other[s] != target[s] for s in fields + ["a", "b"]):
                            better.append(name)
                    self.assertEqual(grouped[item], sorted(better))
