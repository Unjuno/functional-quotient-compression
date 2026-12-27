import csv
import json
from pathlib import Path

import numpy as np


def get(k):
    return json.loads(Path("runs/" + k + ".json").read_text())


def measure(y, p):
    return np.mean(2 * (y * p).sum(1) / np.maximum(1, y.sum() + p.sum(1)))


def score():
    d = get("fresh")
    rows = d["rows"]
    heads = get("fresh-heads")
    a = get("dev")["rows"]
    y = np.array([r["y"] for r in rows])
    cross = np.array([r["cross"] for r in rows])
    hard = np.array([r["gap"] >= 60 and not r["y"] for r in rows])
    ids = np.array([r["block"] for r in rows])
    blocks = np.unique(ids)
    base = measure(y[cross], np.ones((1, cross.sum())))
    rec = {}
    loo = {}
    for k in dict.fromkeys(r["method"] for r in heads):
        h = [r for r in heads if r["method"] == k]
        p = np.array([r["pred"] for r in h])
        f = measure(y[cross], p[:, cross])
        loo[k] = np.array(
            [measure(y[cross & (ids != b)], p[:, cross & (ids != b)]) for b in blocks]
        )
        extra = h[0]["bytes"]
        wall = np.mean([r["seconds"] for r in h])
        rec[k] = {
            "method": k,
            "f1": f,
            "always": base,
            "hard_fpr": p[:, hard].mean(),
            "cross_hard_fpr": p[:, hard & cross].mean(),
            "same_year_fpr": p[:, hard & ~cross].mean(),
            "head": extra,
            "bytes": extra
            + (
                0
                if k == "calendar"
                else d["encoder"] + Path("bands.csv").stat().st_size
            ),
            "head_s": wall,
            "encoder_s": 0 if k == "calendar" else d["wall"],
            "fit_s": np.mean([r["fit"] for r in h]),
            "updates": 0 if k == "shift" else 80,
            "tokens": 0 if k == "calendar" else len(y) * 9,
            "seed_f1": json.dumps([measure(y[cross], v[None, cross]) for v in p]),
        }
    best = max((k for k in rec if k != "view"), key=lambda k: rec[k]["f1"])
    v = rec["view"]
    n = rec["native"]
    decision = "FAIL"
    if (
        v["f1"] >= max(n["f1"], rec["gate"]["f1"]) + 0.01
        and v["f1"] > rec["shift"]["f1"]
        and v["hard_fpr"] <= n["hard_fpr"] + 0.02
    ):
        decision = "PROMISING"
    if (
        v["f1"] >= rec[best]["f1"] + 0.02
        and v["hard_fpr"] <= n["hard_fpr"] + 0.01
        and v["bytes"] < rec["private"]["bytes"]
    ):
        decision = "PASS"
    windows = len({r["window"] for r in rows})
    if (
        set(ids) & {r["block"] for r in a}
        or windows < 100
        or y[cross].sum() < 80
        or hard.sum() < 80
        or n["f1"] < base
    ):
        decision = "NOT ESTABLISHED"
    return list(rec.values()), {
        "decision": decision,
        "best": best,
        "windows": windows,
        "blocks": len(blocks),
        "cross": int(cross.sum()),
        "positive": int(y[cross].sum()),
        "hard": int(hard.sum()),
        "same": int((hard & ~cross).sum()),
        "loo": {
            k: [float(min(loo["view"] - v)), float(max(loo["view"] - v))]
            for k, v in loo.items()
        },
    }


if __name__ == "__main__":
    rows, info = score()
    print(info)
    Path("runs/decision.json").write_text(json.dumps(info, indent=2))
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
