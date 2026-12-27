import csv
import json
from pathlib import Path

import numpy as np


def miou(cm):
    z = np.asarray(cm)
    tp = np.diag(z)
    u = z.sum(0) + z.sum(1) - tp
    return float(np.mean(tp[u > 0] / u[u > 0]))


def score():
    log = json.loads(Path("runs/fresh.json").read_text())
    rows = []
    report = {}
    support = []
    passed = []
    partial = []
    for s in "LS":
        d = log[s]
        n = len(d["evaluation"]["tiles"])
        results = {}
        loo = {}
        for k, a in d["methods"].items():
            cm = np.array([r["cm"] for r in a])
            fs = [miou(x.sum(0)) for x in cm]
            loo[k] = np.mean([[miou(x.sum(0) - c) for c in x] for x in cm], 0)
            wall = a[0]["wall"] + np.mean([r["head_s"] for r in a]) + d["generator_s"]
            entry = {
                "source": s,
                "method": k,
                "miou": np.mean(fs),
                "extra_bytes": a[0]["bytes"],
                "bytes": log["common"] + a[0]["bytes"],
                "kernel_rel": a[0]["error"],
                "images": n,
                "tokens": n * 65,
                "wall_s": wall,
                "fps": n / wall,
                "fit_s": np.mean([r["fit_s"] for r in a]),
                "updates": 0,
                "seed_miou": json.dumps(fs),
            }
            results[k] = entry
            rows.append(entry)
        f = {k: r["miou"] for k, r in results.items()}
        best = max((k for k in f if k not in ["view", "reference"]), key=f.get)
        support.append(
            len(d["evaluation"]["groups"]) >= 8
            and f["reference"] >= 0.2
            and f["native"] >= 0.1
        )
        passed.append(
            f["view"] >= f[best] + 0.005
            and results["view"]["bytes"] < results["full"]["bytes"]
        )
        partial.append(f["view"] >= f["native"] + 0.003 and f["view"] > f["transpose"])
        report[s] = {
            "best": best,
            "delta": f["view"] - f[best],
            "loo_delta": (loo["view"] - loo[best]).tolist(),
        }
    report["decision"] = (
        "NOT ESTABLISHED"
        if not all(support)
        else "PASS"
        if all(passed)
        else "PROMISING"
        if all(partial)
        else "FAIL"
    )
    return rows, report


if __name__ == "__main__":
    rows, d = score()
    Path("runs/decision.json").write_text(json.dumps(d, indent=2))
    print(d["decision"])
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
