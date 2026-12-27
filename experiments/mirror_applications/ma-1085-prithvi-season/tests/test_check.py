import csv
import json
from pathlib import Path

import numpy as np
import torch
from score import f1, score
from train import init, predict


def read(p):
    return list(csv.DictReader(Path(p).read_text().splitlines()))


def test_holdout():
    a, b = [read("runs/" + s + "-sites.csv") for s in ["dev", "fresh"]]
    for k in ["chip", "site", "year", "zone"]:
        assert not set(r[k] for r in a) & set(r[k] for r in b)
    assert len(a) == 303 and len(b) == 159
    assert all(len({(r["q"], r["s"]) for r in x}) == 8 for x in [a, b])


def test_f1():
    y = np.arange(2)
    assert f1(y, y) == 1 and f1(y, 1 - y) == 0 and f1(y[:1], y[:1]) == 0.5


def test_rotation():
    x = torch.randn(8, 192)
    q = torch.arange(8) // 2
    s = torch.arange(8) % 2
    p = init("view")
    torch.testing.assert_close(predict("view", p, x, q, s), x @ p["w"])
    with torch.no_grad():
        p["m"].normal_()
    torch.testing.assert_close(
        predict("wrong", p, x, q, s), predict("view", p, x, (q + 2) % 4, 1 - s)
    )


def test_replay():
    a = json.loads(Path("runs/fresh-heads.json").read_text())["results"]
    assert len(a) == 27
    for i in range(0, 27, 9):
        x, y = [np.array(a[i + j]["logits"]) for j in [5, 7]]
        assert len(x) == 159 and np.any(x != y) and np.all((x > 0) == (y > 0))
        assert a[i + 2]["head_bytes"] == a[i + 7]["head_bytes"]


def test_decision():
    a, b = score()
    assert (
        b == json.loads(Path("runs/audit.json").read_text()) and b["decision"] == "FAIL"
    )
    for r, t in zip(a, read("RESULTS_CORE.csv"), strict=True):
        assert r["method"] == t["method"]
        for k in ["site_f1", "bytes", "head_bytes", "majority", "L30", "S30"]:
            assert np.isclose(r[k], float(t[k]))
