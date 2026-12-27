import unittest, json, csv
from pathlib import Path
from panel95 import panel
from data import rows
from report95 import current, archive, mark, f1
import numpy as np


class Test(unittest.TestCase):
    def test_split(self):
        a, b = panel(False), panel(True)
        for k in ["SITE_ID", "year", "Chip"]:
            assert not {x[k] for x in a} & {x[k] for x in b}
        assert not {x["Chip"] for x in a + b} & {
            x["Chip"] for x in rows(True) + rows(False)
        }
        assert (len(a), len(b)) == (385, 128)

    def test_scores(self):
        a = json.loads(Path("runs/fresh-heads.json").read_text())
        assert len(a) == 78 and len(current()) == 26
        assert f1(np.zeros(2), np.zeros(2)) == 0.5
        for r in current():
            s = [
                v
                for v in a
                if (v["k"], v["m"], v["dst"]) == (r["model"], r["method"], r["target"])
            ]
            assert {v["seed"] for v in s} == {95, 195, 295}
            assert all(v["src"] != v["dst"] and len(v["pred"]) == r["n"] for v in s)
            assert (r["n"], r["sites"]) == (
                (20, 7) if r["target"] == "L30" else (108, 14)
            )
            if r["target"] == "L30" and r["method"] == "native":
                assert r["quality"] < r["majority"]
            assert r["seconds"] > 0 and r["bytes"] > r["head"] > 0

    def test_archive(self):
        a, b = archive()
        assert b == json.loads(Path("runs/pins.json").read_text()) and len(b) == 16
        assert len(a) == 501 and sum(r["rows"] for r in a) == 967
        assert sum(r["pareto"] is None for r in a) == 182

    def test_front(self):
        a = [
            dict(bytes=1, seconds=t, quality=q) for t, q in [(1, 1), (1, 2), (None, 3)]
        ]
        mark(a)
        assert [r["pareto"] for r in a] == [False, True, None]
        mark(a, True)
        assert [r["storage_front"] for r in a] == [True, False, False]

    def test_tables(self):
        for p, a in [
            ("RESULTS_CORE.csv", current()),
            ("runs/archive.csv", archive()[0]),
        ]:
            assert list(csv.DictReader(Path(p).read_text().splitlines())) == [
                {k: "" if v is None else str(v) for k, v in r.items()} for r in a
            ]
