import csv
from pathlib import Path

import numpy as np
import torch
from kernel90 import nm, rotate, solve
from score90 import f1, get, score


def test_separation():
    a, b = [get(k + "-sites")["rows"] for k in ["dev", "fresh"]]
    for key in ["block", "window"]:
        assert not set(r[key] for r in a) & set(r[key] for r in b)
    assert not set(sum([nm(i) for i in [-2, 0, 2]], [])) & set(nm(-1) + nm(1))


def test_rotation():
    torch.manual_seed(90)
    x, y = torch.randn(2, 2, 196608, dtype=torch.float64)
    q = solve(x, y, False)
    torch.testing.assert_close(rotate(rotate(x, q), q.mT), x)
    assert (rotate(x, q) - y).norm() <= (x - y).norm()


def test_inputs():
    d = get("fresh")
    assert d["calibration"] == Path("bands.csv").stat().st_size
    assert len(d["rows"]) == 18
    for r in d["rows"]:
        assert r["nm"] == nm(r["offset"])
        assert np.array(r["pred"]).shape == (3, len(get("fresh-sites")["rows"]), 13)
        assert r["rmse"] >= 0
        if r["method"] == "native":
            assert r["rmse"] == r["drift"] == 0
        assert r["sha"] == next(
            a["sha"] for a in get("dev")["rows"] if a["method"] == r["method"]
        )


def test_metric():
    y = np.eye(3)
    np.testing.assert_array_equal(f1(y, np.stack([y, 1 - y])), [1, 0])


def test_table():
    rows, d = score()
    for a, b in zip(
        rows,
        csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()),
        strict=True,
    ):
        assert int(b["bytes"]) == a["bytes"] and np.isclose(a["f1"], float(b["f1"]))
    assert d in Path("STATUS.md").read_text()


def test_diagnostic():
    from diag90 import compare

    rows = compare()
    assert len(rows) == 12
    for a, b in zip(
        rows,
        csv.DictReader(Path("runs/diagnostic.csv").read_text().splitlines()),
        strict=True,
    ):
        assert np.isclose(a["f1"], float(b["f1"])) and a["bytes"] == int(b["bytes"])
