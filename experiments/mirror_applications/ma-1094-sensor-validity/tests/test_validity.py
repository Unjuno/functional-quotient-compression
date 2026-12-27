import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from run94 import methods, occlude, prior
from score94 import report


def data():
    return json.loads(Path("runs/fresh.json").read_text())


def test_sites():
    seen = prior()
    for group in data()["sites"].values():
        for a, b in group:
            assert a["sample"] == b["sample"]
            key = round(a["lat"], 2), round(a["lon"], 2)
            assert key not in seen
            seen.add(key)


def test_occlusion():
    x = torch.ones(4, 2, 64, 64)
    z = occlude(x, torch.zeros(1, 2, 1, 1))
    assert (
        z.sum() == x.numel() * 0.75
        and x.min() == 1
        and z[:, :, 16:48, 16:48].max() == 0
    )


def test_policy():
    a = data()
    dev = json.loads(Path("runs/development.json").read_text())
    assert a["sha"] == dev["sha"]
    for k in methods:
        b = a["bundles"][k]
        assert (
            b["aux_sha"]
            == hashlib.sha256(Path("runs/" + k + ".st").read_bytes()).hexdigest()
        )
        for n in ["factor_sha", "bytes", "thresholds", "aux_sha"]:
            assert b[n] == dev["bundles"][k][n]
    for r in a["rows"]:
        t = a["bundles"][r["method"]]["thresholds"][int(r["target"] == "S2L2A")]
        ok = np.array(r["disagreement"]) <= t
        np.testing.assert_array_equal(ok, r["accepted"])
        np.testing.assert_allclose(np.where(ok, r["mae"], r["affine"]), r["fallback"],rtol=1e-6,atol=1e-7)


def test_table():
    rows, d = report()
    assert d in Path("STATUS.md").read_text() and len(rows) == 12
    for r, s in zip(
        rows,
        csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()),
        strict=True,
    ):
        assert np.isclose(r["mae"], float(s["mae"])) and r["bytes"] == int(s["bytes"])
