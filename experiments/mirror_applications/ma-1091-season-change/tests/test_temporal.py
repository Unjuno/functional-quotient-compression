import csv
from datetime import date
from pathlib import Path

import numpy as np
import torch
from fit91 import init, predict
from score91 import get, score


def test_pairs():
    a, b = [get(k)["rows"] for k in ["dev", "fresh"]]
    for k in ["window", "block"]:
        assert not {r[k] for r in a} & {r[k] for r in b}
    for rows in (a, b):
        assert len(set((r["window"], r["before"], r["after"]) for r in rows)) == len(
            rows
        )
        for r in rows:
            u, v = [date.fromisoformat(r[k]) for k in ["before", "after"]]
            assert u <= v and r["cross"] == (u.year != v.year)
            if not r["cross"]:
                assert not r["y"] and r["gap"] >= 60


def test_rotations():
    p = init("view")
    p.update(mu=torch.zeros(192), sd=torch.ones(192))
    q = torch.randint(0, 4, (20, 2))
    x = torch.randn(20, 2, 192)
    torch.testing.assert_close(predict("native", p, x, q), predict("view", p, x, q))
    with torch.no_grad():
        p["m"].normal_()
    torch.testing.assert_close(
        predict("shift", p, x, q), predict("view", p, x, (q + 2) % 4)
    )


def test_f1():
    rows, info = score()
    a = get("fresh")["rows"]
    y = np.array([r["y"] for r in a])
    m = np.array([r["cross"] for r in a])
    for row in rows:
        scores = []
        for r in get("fresh-heads"):
            if r["method"] != row["method"]:
                continue
            p = np.array(r["pred"])
            tp = (m & (y == 1) & (p == 1)).sum()
            scores.append(2 * tp / max(1, 2 * tp + (m & (p != y)).sum()))
        assert len(scores) == 3 and np.isclose(np.mean(scores), row["f1"])
    assert info == get("decision")


def test_bytes():
    assert get("fresh")["sha"] == get("dev")["sha"]
    rows, _ = score()
    for r, t in zip(
        rows,
        csv.DictReader(Path("RESULTS_CORE.csv").read_text().splitlines()),
        strict=True,
    ):
        assert r["bytes"] == int(t["bytes"]) and np.isclose(
            r["hard_fpr"], float(t["hard_fpr"])
        )
    assert rows[2]["head"] == rows[6]["head"]
