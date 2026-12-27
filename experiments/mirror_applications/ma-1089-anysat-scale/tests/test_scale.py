import csv
import json
from pathlib import Path

import numpy as np
import torch
from report89 import report
from run89 import apply, methods, operator, rotation


def data():
    return json.loads(Path("runs/fresh.json").read_text())


def test_operators():
    q = rotation(torch.randn(2, 48, 16, 16, dtype=torch.float64))
    x = torch.randn(1, 16, 768, dtype=q.dtype)
    y = apply(x, operator("view", q, 0, 3))
    torch.testing.assert_close(apply(y, operator("inverse", q, 0, 3)), x)
    torch.testing.assert_close(apply(y, q[0]), apply(x, operator("view", q, 0, 4)))
    assert torch.equal(operator("swapped", q, 1, 3), q[0])
    assert torch.equal(operator("fixed", q, 1, 4), q[1])


def test_counts():
    a = data()["rows"]
    assert len(a) == 38
    assert len({(r["sensor"], r["ratio"], r["method"]) for r in a}) == 38
    totals = None
    for r in a:
        assert [v["seed"] for v in r["records"]] == [89, 189, 289]
        for v in r["records"]:
            cm = np.array(v["counts"])
            assert cm.shape == (64, 5, 5)
            if totals is None:
                totals = cm.sum(2)
            np.testing.assert_array_equal(cm.sum(2), totals)


def test_fixed():
    a = data()["rows"]
    for s in ("s1", "s2"):
        d = {r["method"]: r for r in a if r["ratio"] == 3 and r["sensor"] == s}
        assert set(d) == set(methods)
        for x, y in zip(d["view"]["records"], d["fixed"]["records"], strict=True):
            assert x["counts"] == y["counts"]


def test_bytes():
    a = data()
    assert a["backbone"]["bytes"] == 403812752
    for k in methods:
        v = [r["records"] for r in a["rows"] if r["method"] == k]
        for g in zip(*v, strict=True):
            replay = json.loads(Path("runs/replay.json").read_text())
            match = [
                row
                for row in replay
                if row["seed"] == g[0]["seed"] and row["method"] == k
            ]
            assert len(match) == 1 and len(match[0]["body_sha"]) == 64
            assert {t["sha"] for t in g} == set(match[0]["orders"])
            assert len({t["bytes"] for t in g}) == 1
            assert all(
                set(order) == {"method", "sensors", "scale", "labels"}
                for order in match[0]["orders"].values()
            )


def test_table():
    rows, info = report()
    assert info == json.loads(Path("runs/decision.json").read_text())
    for a, b in zip(
        rows,
        csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()),
        strict=True,
    ):
        assert a["bytes"] == int(b["bytes"]) and np.isclose(a["miou"], float(b["miou"]))
