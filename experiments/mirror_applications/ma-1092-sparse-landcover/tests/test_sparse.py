import csv
from pathlib import Path

import numpy as np
from score92 import f1, get, methods, pairs, score


def test_split():
    d = get("fresh")
    assert d["facts"]["nearest_prior_km"] > 5
    assert not set(d["names"]) & set(get("dev")["names"])
    for p in Path("..").glob("ma-1087*/runs/fresh.json"):
        assert not set(d["names"]) & set(
            __import__("json").loads(p.read_text())["fresh"]["names"]
        )


def test_budget():
    y = np.array(get("dev")["labels"])
    rows = get("fresh-pred")["rows"]
    assert len(rows) == 70
    for seed in [92, 192, 292, 392, 492]:
        for n in (4, 16):
            a = [r for r in rows if r["seed"] == seed and r["shots"] == n]
            assert len(a) == len(methods)
            for r in a:
                assert r["indices"] == a[0]["indices"]
                for (u, v), idx in zip(pairs[2:], r["indices"], strict=True):
                    assert (
                        len(set(idx)) == 2 * n
                        and sum(y[idx] == u) == sum(y[idx] == v) == n
                    )


def test_retention():
    rows = get("fresh-pred")["rows"]
    for k in methods:
        a = [r for r in rows if r["method"] == k]
        assert all(r["pred"][:2] == a[0]["pred"][:2] for r in a)
        assert len({r["total"] - r["base"] for r in a}) == 1


def test_results():
    y = np.arange(2)
    assert f1(y, y) == 1 and f1(y, 1 - y) == 0
    rows, d = score()
    assert d in Path("STATUS.md").read_text()
    for a, b in zip(
        rows,
        csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()),
        strict=True,
    ):
        assert a["bytes"] == int(b["bytes"]) and np.isclose(a["f1"], float(b["f1"]))


def test_half():
    a = get("half")
    assert len(a) == 10 and all(r["flips"] == 0 and r["increment"] == 5014 for r in a)
