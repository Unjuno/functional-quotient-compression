import csv
import json
from pathlib import Path

import numpy as np
from score import get, macro, score


def test_identity():
    a, b = get("dev"), get("fresh")
    ref = json.loads(
        Path("../ma-1079-dofa-wavelength-filter/runs/DEVELOPMENT.json").read_text()
    )
    for n in ["trunk", "generator"]:
        k = ref[n]["file"]
        assert a[k] == b[k] and b[k]["sha"] == ref[n]["sha256"]
    assert a["train"]["names"] == b["cal"]["names"]
    assert not set(a["train"]["names"]) & set(b["fresh"]["names"])
    assert b["fresh"]["nearest_prior_km"] > 5


def test_mask():
    a = get("dev")["train"]["masks"]
    b = get("fresh")
    assert not set(a) & set(b["fresh"]["masks"])
    for m, d in b["fresh"]["masks"].items():
        assert (
            d["nm"]
            == [x for i, x in enumerate(a[""]["nm"]) if str(i) not in m]
            == b["cal"]["masks"][m]["nm"]
        )
    assert np.linalg.matrix_rank([[int(str(i) in m) for i in range(8)] for m in a]) == 4


def test_f1():
    y = np.arange(10)
    assert macro(y, y) == 1 and macro(y, np.roll(y, 1)) == 0


def test_scores():
    rows, info = score()
    assert info == get("decision")
    for r, s in zip(
        rows,
        csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()),
        strict=True,
    ):
        assert r["bytes"] == int(s["bytes"]) and np.isclose(r["f1"], float(s["f1"]))


def test_seeds():
    a = get("fresh-heads")
    n = get("fresh")["fresh"]["n"]
    assert len(a) == 27
    for seed in [87, 187, 287]:
        methods = {r["method"]: r for r in a if r["seed"] == seed}
        assert len(methods) == 9 and methods["view"]["head"] == methods["gate"]["head"]
        for r in methods.values():
            p = np.array(r["pred"])
            assert p.shape == (5, n) and p.min() >= 0 and p.max() < 10


def test_aware():
    y = np.array(get("fresh")["fresh"]["labels"])
    rows = get("fresh-aware") + [r for r in get("fresh-heads") if r["method"] == "cal"]
    for t in csv.DictReader(Path("runs/aware.csv").read_text().splitlines()):
        a = [r for r in rows if r["method"] == t["method"]]
        assert len(a) == 3 and all(r["head"] == int(t["head_bytes"]) for r in a)
        assert np.isclose(
            float(t["f1"]),
            np.mean([macro(y, np.array(p)) for r in a for p in r["pred"]]),
        )
