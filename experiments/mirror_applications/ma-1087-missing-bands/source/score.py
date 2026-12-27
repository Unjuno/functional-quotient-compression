import csv
import json
from pathlib import Path

import numpy as np


def get(n):
    return json.loads(Path("runs/" + n + ".json").read_text())


def macro(y, p):
    h = np.bincount(10 * y + p, minlength=100).reshape(10, 10)
    return (2 * h.diagonal() / np.maximum(1, h.sum(0) + h.sum(1))).mean()


def score():
    log = get("fresh")
    data = get("fresh-heads")
    y = np.array(log["fresh"]["labels"])
    shared = log["native.st"]["bytes"] + log["trunk.st"]["bytes"]
    masks = log["fresh"]["masks"]
    wall = sum(r["kernel_s"] + r["wall"] for r in masks.values())
    result = {}
    rows = []
    for k in dict.fromkeys(r["method"] for r in data):
        a = [r for r in data if r["method"] == k]
        f = np.array([[macro(y, np.array(p)) for p in r["pred"]] for r in a])
        result[k] = f
        head_s = np.mean([r["seconds"] for r in a])
        rows.append(
            dict(
                method=k,
                f1=f.mean(),
                head=a[0]["head"],
                bytes=shared + a[0]["head"],
                images=len(y),
                forwards=len(y) * len(masks),
                tokens=len(y) * len(masks) * 17,
                encoder_s=wall,
                head_s=head_s,
                fps=len(y) * len(masks) / (wall + head_s),
                updates=0 if k == "wrong" else 60,
                fit_s=np.mean([r["fit"] for r in a]),
                seed_f1=json.dumps(f.mean(1).tolist()),
                **{"missing_" + m: v for m, v in zip(masks, f.mean(0))},
            )
        )
    best = max(
        (k for k in result if k not in ("cal", "view", "wrong")),
        key=lambda k: result[k].mean(),
    )
    v = result["view"]
    gap = v - result[best]
    sizes = {r["method"]: r["bytes"] for r in rows}
    d = "FAIL"
    if sizes["view"] < sizes["bank"] and v.mean() > result["wrong"].mean():
        if v.mean() >= 0.005 + max(result[k].mean() for k in ("joint", "mask")):
            d = "PROMISING"
        if gap.mean() >= 0.01 and sum(gap.mean(0) > 0) >= 4:
            d = "PASS"
    if len(y) < 150 or len(set(y)) < 8 or result["cal"].mean() < 0.30:
        d = "NOT ESTABLISHED"
    return rows, {
        "decision": d,
        "best": best,
        "delta_per_mask": gap.mean(0).tolist(),
        "delta_per_seed": gap.mean(1).tolist(),
        "cal_delta": (v - result["cal"]).mean(0).tolist(),
    }


if __name__ == "__main__":
    rows, info = score()
    print(info)
    Path("runs/decision.json").write_text(json.dumps(info, indent=2))
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
