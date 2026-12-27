import csv
import json
from pathlib import Path

import numpy as np
import torch
from report93 import score
from run93 import budgets, build, families, recover, stress


def test_rebuild():
    torch.manual_seed(93)
    a = torch.randn(1024, 768)
    for k, b in stress(a).items():
        assert np.isclose(
            float(
                torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0)
            ),
            float(k),
            atol=1e-5,
        )
    for k in families:
        d = build(a, b, k, 1024)
        assert d["index"].dtype == torch.int16 and len(d["index"].unique()) == 1024
        torch.testing.assert_close(recover(dict(d, source=a)), b)


def records():
    return json.loads(Path("runs/fresh.json").read_text())


def test_split():
    a = records()
    for k in ["tiles", "groups"]:
        assert not set(a["train"][k]) & set(a["eval"][k])
    assert len(a["eval"]["groups"]) == 11
    assert len(a["rows"]) == 85


def test_mass():
    a = records()
    ref = None
    for r in a["rows"]:
        assert [v["seed"] for v in r["records"]] == [93, 193, 293]
        for v in r["records"]:
            for key in ["cm", "left"]:
                cm = np.array(v[key])
                if ref is None:
                    ref = cm.sum(2)
                assert cm.shape == (11, 7, 7) and np.array_equal(cm.sum(2), ref)


def test_curves():
    rows, d = score()
    assert d == json.loads(Path("runs/decision.json").read_text())
    for c in d["front"]:
        for k in families:
            v = [r for r in rows if r["method"] == k and r["condition"] == c]
            assert [r["rows"] for r in v] == budgets
            assert max(np.diff([r["error"] for r in v])) < 1e-6
            assert v[-1]["error"] < 1e-6
            assert min(np.diff([r["bytes"] for r in v])) > 0
    for a, b in zip(
        rows,
        csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()),
        strict=True,
    ):
        assert np.isclose(a["miou"], float(b["miou"])) and a["bytes"] == int(b["bytes"])


def test_native():
    a = records()["rows"]
    for x, y in zip(a[0]["records"], a[1]["records"], strict=True):
        assert x["cm"] == y["cm"]
