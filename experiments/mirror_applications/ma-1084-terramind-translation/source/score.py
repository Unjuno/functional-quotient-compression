import csv
import json

import numpy as np
from factors import methods
from native import mods


def frechet(x, y):
    # empirical covariance root represented by centered sample matrices
    a, b = [(z - z.mean(0)) / np.sqrt(len(z) - 1) for z in (x, y)]
    return float(
        np.sum((x.mean(0) - y.mean(0)) ** 2)
        + (a * a).sum()
        + (b * b).sum()
        - 2 * np.linalg.svd(a @ b.T, compute_uv=False).sum()
    )


def summarize(path):
    data = list(csv.DictReader(open(path)))
    out = []
    good = []
    partial = []
    support = []
    for m in mods:
        results = {}
        losses = {}
        for k in methods:
            rows = [r for r in data if r["target"] == m and r["method"] == k]
            n = np.array([int(r["n"]) for r in rows])

            def vals(key, rows=rows):
                return np.array([float(r[key]) for r in rows])

            def mat(key, rows=rows):
                return np.concatenate([json.loads(r[key]) for r in rows])

            losses[k] = vals("mae")
            rec = {
                "target": m,
                "method": k,
                "sites": int(n.sum()),
                "shards": len(rows),
                "bytes": int(rows[0]["bytes"]),
                "factor_bytes": int(rows[0]["factor_bytes"]),
                "mae": np.average(losses[k], weights=n),
                "rmse": np.sqrt(np.average(vals("rmse") ** 2, weights=n)),
                "shift": np.average(vals("shift"), weights=n),
                "bias_sd": json.dumps(
                    np.average(
                        [json.loads(r["bias"]) for r in rows], weights=n, axis=0
                    ).tolist()
                ),
                "pooled_fd": frechet(mat("pred"), mat("truth")),
                "agreement": np.average(vals("agreement"), weights=n),
                "relative_error": vals("relative_error")[0],
                "fps": n.sum() / vals("wall_s").sum(),
                "token_s": vals("token_s").sum(),
                "wall_s": vals("wall_s").sum(),
                "median_reload_s": np.median(vals("reload_s")),
                "logit_macs": int(vals("tokens").sum()) * 192 * 15360,
                "updates": 0,
            }
            results[k] = rec
            out.append(rec)
        v = results["view"]
        base = results["native"]
        best = min((k for k in methods if k != "view"), key=lambda k: results[k]["mae"])
        support.append(
            v["sites"] >= 24 and v["shards"] >= 6 and base["mae"] < base["shift"]
        )
        good.append(
            v["bytes"] < base["bytes"]
            and v["bytes"] <= results["independent"]["bytes"]
            and v["mae"] <= 0.99 * results[best]["mae"]
            and np.mean(losses["view"] < losses[best]) >= 0.75
        )
        partial.append(
            v["bytes"] < base["bytes"]
            and v["mae"] < min(base["mae"], results["shared96"]["mae"])
        )
    return out, (
        "NOT ESTABLISHED"
        if not all(support)
        else "PASS"
        if all(good)
        else "PROMISING"
        if all(partial)
        else "FAIL"
    )


if __name__ == "__main__":
    rows, d = summarize("runs/fresh.csv")
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, rows[0], lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(d)
