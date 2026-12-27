import csv
import json
from pathlib import Path

import numpy as np
from score import miou, score


def log():
    return json.loads(Path("runs/fresh.json").read_text())


def test_partition():
    a = log()
    for p in ("train", "evaluation"):
        assert a["L"][p]["tiles"] == a["S"][p]["tiles"]
    for k in "LS":
        x, y = a[k]["train"], a[k]["evaluation"]
        assert len(set(x["groups"]) | set(y["groups"])) == 29
        assert len(x["groups"]) == 18 and len(y["groups"]) == 11
        assert len(set(x["tiles"]) | set(y["tiles"])) == 362
        assert not set(x["tiles"]) & set(y["tiles"])


def test_counts():
    a = log()
    ref = None
    for k in "LS":
        for name, rr in a[k]["methods"].items():
            assert [r["seed"] for r in rr] == [88, 188, 288]
            for r in rr:
                c = np.array(r["cm"])
                assert c.shape == (11, 7, 7) and c.min() >= 0
                if ref is None:
                    ref = c.sum(2)
                assert np.array_equal(c.sum(2), ref)


def test_metric():
    assert miou(np.eye(7)) == 1
    assert miou(np.roll(np.eye(7), 1, 0)) == 0
    assert miou(np.diag([1, 0])) == 1


def test_table():
    rows, r = score()
    assert r == json.loads(Path("runs/decision.json").read_text())
    for x, y in zip(
        rows,
        csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()),
        strict=True,
    ):
        assert (x["method"], x["source"]) == (y["method"], y["source"])
        assert int(y["bytes"]) == x["bytes"] == log()["common"] + x["extra_bytes"]
        assert abs(x["miou"] - float(y["miou"])) < 1e-10


def test_alignment():
    a = log()
    for s in "LS":
        m = {k: v[0] for k, v in a[s]["methods"].items()}
        assert m["view"]["error"] <= m["native"]["error"] <= m["transpose"]["error"]
        assert m["view"]["bytes"] == m["block"]["bytes"] < m["full"]["bytes"]


def test_swaps():
    from swaps import compare

    for a, b in zip(
        compare(),
        csv.DictReader(Path("runs/swaps.csv").read_text().splitlines()),
        strict=True,
    ):
        assert a["method"] == b["method"] and np.isclose(a["miou"], float(b["miou"]))
