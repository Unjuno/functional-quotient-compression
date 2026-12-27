import csv
import json
from pathlib import Path

import numpy as np
from train92 import methods, pairs


def get(k):
    return json.loads(Path("runs/" + k + ".json").read_text())


def f1(y, p):
    return sum(
        ((y == c) & (p == c)).sum() / max(1, (y == c).sum() + (p == c).sum())
        for c in [0, 1]
    )


def score():
    d = get("fresh")
    t = np.array(d["labels"])
    data = get("fresh-pred")["rows"]
    out = {}
    common = sum(d[k]["bytes"] for k in ["native.st", "trunk.st"])
    for k in methods:
        rows = [r for r in data if r["method"] == k]
        v = np.array(
            [
                [
                    f1(t[(t == a) | (t == b)] == a, np.array(p))
                    for (a, b), p in zip(pairs, r["pred"], strict=True)
                ]
                for r in rows
            ]
        )
        r = rows[0]
        out[k] = {
            "method": k,
            "f1": v[:, 2:].mean(),
            "shots4": v[::2, 2:].mean(),
            "shots16": v[1::2, 2:].mean(),
            "old": v[:, :2].mean(),
            "increment": r["total"] - r["base"],
            "head": r["total"],
            "bytes": common + r["total"],
            "fit4": np.mean([a["fit_s"] for a in rows[::2]]),
            "fit16": np.mean([a["fit_s"] for a in rows[1::2]]),
            "updates": 0 if k == "centroid" else 240,
            "encoder_s": d["seconds"],
            "head_s": np.mean([a["wall"] for a in rows]),
            "images": len(t),
            "tokens": len(t) * 17,
            "tasks": json.dumps(v[:, 2:].mean(0).tolist()),
            "seed_f1": json.dumps(v[:, 2:].reshape(5, 2, 3).mean((1, 2)).tolist()),
        }
    v = out["view"]
    b = out["independent"]
    decision = "FAIL"
    if v["increment"] < b["increment"]:
        if v["f1"] >= b["f1"] - 0.02 and v["f1"] > max(
            out[k]["f1"] for k in ["gate", "wrong"]
        ):
            decision = "PROMISING"
        if (
            v["f1"] >= b["f1"] - 0.01
            and v["f1"]
            >= max(r["f1"] for k, r in out.items() if k not in ("view", "independent"))
            + 0.005
        ):
            decision = "PASS"
    if min(np.bincount(t, minlength=10)) < 20 or b["f1"] < 0.65:
        decision = "NOT ESTABLISHED"
    return list(out.values()), decision


if __name__ == "__main__":
    rows, d = score()
    print(d)
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
