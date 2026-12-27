import csv
import json
from pathlib import Path

import numpy as np
from audit import audit
from score import f1, read, score, tasks, xy


def test_split():
    a, b = read("dev"), read("fresh")
    assert len(set(r["id"] for r in a + b)) == 1024
    assert all(int(r["range"]) % 4 < 2 for r in a)
    assert all(int(r["range"]) % 4 >= 2 for r in b)
    x, y = [np.array([xy(r["id"]) for r in rows]) for rows in (a, b)]
    assert ((x[:, None] - y) ** 2).sum(-1).min() > 100


def test_labels():
    a = read("dev")
    cut = np.sort(
        np.array([[float(r[t]) for t in tasks] for r in a], dtype=np.float32), 0
    )[255]
    d = json.loads(Path("runs/fresh-pred.json").read_text())
    np.testing.assert_array_equal(cut, d["cut"])
    assert len(d["rows"]) == 24
    for r in d["rows"]:
        p = np.array(r["pred"])
        assert p.shape == (512, 4) and set(p.flat) == {0, 1}


def test_metric():
    y = np.array([1, 0, 1, 0])
    assert f1(y, y) == 1 and f1(y, 1 - y) == 0 and np.isclose(f1(y, y * 0), 1 / 3)


def test_summary():
    out, d, k = score()
    assert d == "PROMISING" and k == "rank3"
    for r, t in zip(
        out,
        csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()),
        strict=True,
    ):
        assert r["bytes"] == r["index"] + r["head"] == int(t["bytes"])
        assert np.isclose(r["f1"], float(t["f1"]))


def test_sensitivity():
    a = audit()
    assert a == json.loads(Path("runs/audit.json").read_text())
    assert max(a["rank3"]["loo"]) < 0 < min(a["flipped"]["loo"])
