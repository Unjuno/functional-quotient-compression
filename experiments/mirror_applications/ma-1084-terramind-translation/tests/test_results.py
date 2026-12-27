import csv
import json
from pathlib import Path

import numpy as np
from factors import methods
from native import mods
from score import frechet, summarize


def test_fd():
    x = np.arange(32).reshape(8, 4)
    assert abs(frechet(x, x + 2) - 16) < 1e-8


def test_sites():
    seen = set()
    groups = json.loads(Path("runs/fresh.json").read_text())["sites"]
    assert (
        list(map(int, groups))
        == json.loads(Path("PROTOCOL.json").read_text())["fresh"]["worlds_or_seeds"]
    )
    for pairs in groups.values():
        for a, b in pairs:
            assert a["name"] == b["name"] and a["sample"] == b["sample"]
            assert a["bands"] == ["vv", "vh"]
            assert b["bands"] == [
                "B01",
                "B02",
                "B03",
                "B04",
                "B05",
                "B06",
                "B07",
                "B08",
                "B8A",
                "B09",
                "B11",
                "B12",
            ]
            key = round(a["lat"], 2), round(a["lon"], 2)
            assert key not in seen
            seen.add(key)


def test_measurements():
    rows = list(csv.DictReader(Path("runs/fresh.csv").read_text().splitlines()))
    groups = json.loads(Path("runs/fresh.json").read_text())["sites"]
    assert len(rows) == len(groups) * len(mods) * len(methods)
    assert len({int(r["bytes"]) - int(r["factor_bytes"]) for r in rows}) == 1
    for m in mods:
        for k in methods:
            sub = [r for r in rows if r["method"] == k and r["target"] == m]
            assert [r["shard"] for r in sub] == list(groups)
            assert len({r["sha"] for r in sub}) == 1
            for r in sub:
                assert int(r["tokens"]) == 16 * len(groups[r["shard"]])
                assert 0 < float(r["token_s"]) < float(r["wall_s"])
                assert 0 <= float(r["mae"]) <= float(r["rmse"])
                bias = np.asarray(json.loads(r["bias"]))
                np.testing.assert_allclose(
                    bias,
                    (
                        np.array(json.loads(r["pred"]))
                        - np.array(json.loads(r["truth"]))
                    ).mean(0),
                    atol=2e-5,
                )
                if k == "native":
                    assert (
                        float(r["agreement"]) == 1 and float(r["relative_error"]) == 0
                    )


def test_table():
    rows, d = summarize("runs/fresh.csv")
    saved = list(csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()))
    assert len(rows) == len(saved) == 18
    for a, b in zip(rows, saved):
        for k, v in a.items():
            if isinstance(v, str):
                assert v == b[k]
            else:
                assert np.isclose(float(b[k]), v)
    assert d in Path("STATUS.md").read_text()
