import csv
import json
from pathlib import Path

import numpy as np
from index import tasks, xy


def read(stage):
    return list(csv.DictReader(Path("runs/" + stage + ".csv").read_text().splitlines()))


def f1(y, p):
    return sum(
        ((y == c) & (p == c)).sum(0) / np.maximum(1, (y == c).sum(0) + (p == c).sum(0))
        for c in (0, 1)
    )


def score():
    a, b = read("dev"), read("fresh")
    d = json.loads(Path("runs/fresh-pred.json").read_text())

    def labels(rows):
        return np.array(
            [[float(r[t]) for t in tasks] for r in rows], dtype="float32"
        ) > np.array(d["cut"])

    y = labels(b)
    major = f1(y, np.broadcast_to(labels(a).mean(0) > 0.5, y.shape)).mean()
    result = {}
    out = []
    for k in dict.fromkeys(r["method"] for r in d["rows"]):
        rr = [r for r in d["rows"] if r["method"] == k]
        fs = np.stack([f1(y, np.array(r["pred"])) for r in rr])
        result[k] = fs.mean(0)
        out.append(
            dict(
                method=k,
                f1=fs.mean(),
                majority=major,
                head=rr[0]["head"],
                index=d["index"],
                bytes=d["index"] + rr[0]["head"],
                read_s=d["read_s"],
                head_s=np.mean([r["seconds"] for r in rr]),
                fit_s=np.mean([r["fit"] for r in rr]),
                updates=0 if k == "flipped" else 150,
                cells=len(b),
                tasks=4,
                seed_f1=json.dumps(fs.mean(1).tolist()),
                **dict(zip(tasks, fs.mean(0))),
            )
        )
    best = max((k for k in result if k != "view"), key=lambda k: result[k].mean())
    v = result["view"]
    sizes = {r["method"]: r["head"] for r in out}
    decision = "FAIL"
    if sizes["view"] < sizes["private"]:
        if v.mean() > max(result[k].mean() for k in ["task", "gate", "flipped"]):
            decision = "PROMISING"
        if v.mean() >= result[best].mean() + 0.01 and sum(v > result[best]) >= 3:
            decision = "PASS"
    if (
        any(
            len(rows) < 200
            or min(
                np.bincount([int(xy(r["id"])[0] >= 1300) for r in rows], minlength=2)
            )
            < 40
            for rows in (a, b)
        )
        or len(set(r["range"] for r in b)) < 8
        or result["task"].mean() <= major
    ):
        decision = "NOT ESTABLISHED"
    return out, decision, best


if __name__ == "__main__":
    out, d, k = score()
    print(d, k)
    with open("RESULTS_CORE.csv", "w") as f:
        w = csv.DictWriter(f, out[0], lineterminator="\n")
        w.writeheader()
        w.writerows(out)
