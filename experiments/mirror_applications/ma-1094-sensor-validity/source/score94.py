import csv
import json
from pathlib import Path

import numpy as np


def report():
    a = json.loads(Path("runs/fresh.json").read_text())
    results = {}
    support = []
    passed = []
    partial = []
    for target in ["S1RTC", "S2L2A"]:
        group = {}
        for shift in (False, True):
            for k in ["native", "shared96", "view"]:
                rows = [
                    r
                    for r in a["rows"]
                    if (r["target"], r["shift"], r["method"]) == (target, shift, k)
                ]

                def col(n, rows=rows):
                    return np.concatenate([r[n] for r in rows])

                ok = col("accepted")
                n = len(ok)
                wall = sum(r["wall"] + r["extra"] for r in rows)
                row = {
                    "target": target,
                    "shift": shift,
                    "method": k,
                    "sites": n,
                    "shards": len(rows),
                    "bytes": a["bundles"][k]["bytes"],
                    "coverage": ok.mean(),
                    "accepted_mae": col("mae")[ok].mean() if ok.any() else None,
                    "wall": wall,
                    "fps": n / wall,
                    "tokens": n * 32,
                    "diffusion_steps": n * 8,
                    "updates": 0,
                }
                for name in [
                    "mae",
                    "mismatch",
                    "mean",
                    "affine",
                    "detail",
                    "constant_detail",
                    "center",
                    "disagreement",
                    "fallback",
                ]:
                    row[name] = col(name).mean()
                results[target, shift, k] = group[shift, k] = row
        v = group[False, "view"]
        z = group[True, "view"]
        base = group[False, "native"]
        support.append(
            v["sites"] >= 24 and v["shards"] >= 6 and base["mae"] < base["mismatch"]
        )
        basic = v["mae"] <= base["mae"] * 1.02 and v["mae"] < min(
            v["affine"], v["mean"], v["mismatch"]
        )
        partial.append(basic and z["fallback"] < z["mae"])
        passed.append(
            basic
            and v["bytes"] < base["bytes"]
            and v["mae"] < group[False, "shared96"]["mae"]
            and v["detail"] < v["constant_detail"]
            and z["coverage"] < v["coverage"]
            and all(
                t["coverage"] >= 0.25 and t["accepted_mae"] < t["mae"] for t in [v, z]
            )
        )
    return list(results.values()), "NOT ESTABLISHED" if not all(
        support
    ) else "PASS" if all(passed) else "PROMISING" if all(partial) else "FAIL"


if __name__ == "__main__":
    rows, d = report()
    print(d)
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
