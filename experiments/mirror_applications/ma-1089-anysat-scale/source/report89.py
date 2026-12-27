import csv
import json
from pathlib import Path

import numpy as np
from score import facts


def report():
    log = json.loads(Path("runs/fresh.json").read_text())
    rows = []
    means = {}
    fine = []
    for x in log["rows"]:
        a = x["records"]
        k = x["method"]
        f = [facts(np.array(r["counts"]).sum(0))["miou"] for r in a]
        n = len(a[0]["counts"])
        wall = x["wall"] + np.mean([r["head_s"] for r in a])
        rows.append(
            {
                "sensor": x["sensor"],
                "ratio": x["ratio"],
                "method": k,
                "miou": np.mean(f),
                "extra_bytes": a[0]["bytes"],
                "bytes": log["backbone"]["bytes"] + a[0]["bytes"],
                "wall": wall,
                "fps": n / wall,
                "sites": n,
                "projected_tokens": n * 576,
                "updates": 0,
                "relative_mse": x["relative_mse"],
                "seed_miou": json.dumps(f),
            }
        )
        if x["ratio"] == 1:
            fine.append(np.mean(f))
        else:
            means.setdefault(k, []).append(np.mean(f))
    scores = {k: float(np.mean(v)) for k, v in means.items()}
    best = max((k for k in scores if k != "view"), key=scores.get)
    sizes = {r["method"]: r["bytes"] for r in rows}
    diff = np.array(means["view"]) - means[best]
    v = scores["view"]
    decision = "FAIL"
    if v >= scores["native"] + 0.003 and v > max(scores["fixed"], scores["swapped"]):
        decision = "PROMISING"
    if diff.mean() >= 0.005 and sum(diff > 0) >= 3 and sizes["view"] < sizes["full"]:
        decision = "PASS"
    if np.mean(fine) < 0.15 or n < 40:
        decision = "NOT ESTABLISHED"
    return rows, {
        "decision": decision,
        "best": best,
        "means": scores,
        "fine": fine,
        "deltas": diff.tolist(),
    }


if __name__ == "__main__":
    rows, d = report()
    Path("runs/decision.json").write_text(json.dumps(d, indent=2))
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(d)
