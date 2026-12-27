import csv
import json
from pathlib import Path

import numpy as np


def f1(y, p):
    return sum(
        np.sum((y == c) & (p == c)) / max(1, np.sum(y == c) + np.sum(p == c))
        for c in [0, 1]
    )


def score():
    sites = list(csv.DictReader(Path("runs/fresh-sites.csv").read_text().splitlines()))
    y = np.array([int(r["label"]) for r in sites])
    idx = np.array([r["site"] for r in sites])
    groups = np.unique(idx)
    s = np.array([int(r["s"]) for r in sites])
    enc = json.loads(Path("runs/fresh.json").read_text())
    heads = json.loads(Path("runs/fresh-heads.json").read_text())["results"]

    def per(p):
        return np.array([f1(y[idx == g], p[idx == g]) for g in groups])

    base = per(np.zeros_like(y)).mean()
    out = []
    scores = {}
    for k in dict.fromkeys(r["method"] for r in heads):
        a = [r for r in heads if r["method"] == k]
        ps = np.array([np.array(r["logits"]) > 0 for r in a])
        fs = np.stack([per(p) for p in ps])
        scores[k] = fs.mean(0)
        avg = lambda n: np.mean([r[n] for r in a])
        out.append(
            {
                "method": k,
                "site_f1": fs.mean(),
                "majority": base,
                "head_bytes": a[0]["head_bytes"],
                "bytes": enc["bytes"] + a[0]["head_bytes"],
                "encoder_s": enc["wall"],
                "head_s": avg("head_s"),
                "fit_s": avg("fit"),
                "updates": 100 if k != "wrong" else 0,
                "n": len(y),
                "sites": len(groups),
                "tokens": 10 * len(y),
                "seed_f1": json.dumps(fs.mean(1).tolist()),
                "L30": np.mean([f1(y[s == 0], p[s == 0]) for p in ps]),
                "S30": np.mean([f1(y[s == 1], p[s == 1]) for p in ps]),
            }
        )
    best = max(
        (k for k in scores if k not in ["view", "wrong"]),
        key=lambda k: scores[k].mean(),
    )
    v = scores["view"]
    delta = v - scores[best]
    ok = (
        next(r["bytes"] for r in out if r["method"] == "view")
        < next(r["bytes"] for r in out if r["method"] == "private")
        and v.mean() > scores["wrong"].mean()
    )
    verdict = "FAIL"
    if ok and v.mean() >= max(scores[k].mean() for k in ("native", "gate")) + 0.01:
        verdict = "PROMISING"
    if ok and delta.mean() >= 0.02 and np.mean(delta > 0) >= 0.6:
        verdict = "PASS"
    if (
        len(groups) < 6
        or min(np.bincount(s, minlength=2)) < 20
        or scores["native"].mean() <= base
    ):
        verdict = "NOT ESTABLISHED"
    return out, {
        "decision": verdict,
        "best": best,
        "sites": groups.tolist(),
        "scores": {k: v.tolist() for k, v in scores.items()},
        "wins": int(sum(delta > 0)),
    }


if __name__ == "__main__":
    out, d = score()
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, out[0], lineterminator="\n")
        w.writeheader()
        w.writerows(out)
    Path("runs/audit.json").write_text(json.dumps(d, indent=2))
    print(d["decision"], d["best"], d["wins"])
