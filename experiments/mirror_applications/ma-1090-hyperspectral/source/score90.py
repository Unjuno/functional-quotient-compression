import csv
import json
from pathlib import Path

import numpy as np


def get(n):
    return json.loads(Path("runs/" + n + ".json").read_text())


def f1(y, p):
    return 2 * (y * p).sum((1, 2)) / np.maximum(1, y.sum() + p.sum((1, 2)))


def score():
    train = get("dev-sites")["rows"]
    test = get("fresh-sites")["rows"]
    d = get("fresh")
    y = np.array([r["y"] for r in test])
    results = {}
    for k in dict.fromkeys(r["method"] for r in d["rows"]):
        a = [r for r in d["rows"] if r["method"] == k]
        fs = np.stack([f1(y, np.array(r["pred"])) for r in a])
        total = lambda key, a=a: sum(r[key] for r in a)
        wall = sum(total(key) for key in ("gen_s", "wall", "head_s"))
        results[k] = {
            "method": k,
            "f1": fs.mean(),
            "rmse": total("rmse") / 2,
            "drift": total("drift") / 2,
            "stem": a[0]["stem"],
            "bytes": d["common"] + d["head"] + d["calibration"] + a[0]["stem"],
            "wall_s": wall,
            "gen_s": total("gen_s"),
            "fps": 2 * len(y) / wall,
            "images": 2 * len(y),
            "tokens": 10 * len(y),
            "updates": 0,
            "seed_f1": json.dumps(fs.mean(0).tolist()),
            "minus": fs[0].mean(),
            "plus": fs[1].mean(),
        }
    v = results["view"]
    n = results["native"]
    cmp = [r for k, r in results.items() if k != "view" and r["bytes"] <= v["bytes"]]
    decision = "FAIL"
    if v["f1"] >= n["f1"] - 0.01 and v["bytes"] < n["bytes"]:
        if all(
            v["f1"] > results[k]["f1"] and v["rmse"] < results[k]["rmse"]
            for k in ["rank8", "linear"]
        ):
            decision = "PROMISING"
        if v["f1"] >= max(r["f1"] for r in cmp) + 0.005 and v["rmse"] <= 0.95 * min(
            r["rmse"] for r in cmp
        ):
            decision = "PASS"
    if (
        n["f1"] < 0.35
        or min(len(train), len(test)) < 120
        or set(r["block"] for r in train) & set(r["block"] for r in test)
    ):
        decision = "NOT ESTABLISHED"
    return list(results.values()), decision


if __name__ == "__main__":
    rows, d = score()
    print(d)
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
