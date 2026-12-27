import numpy as np
from score import Path, f1, json, read, tasks


def audit():
    b = read("fresh")
    d = json.loads(Path("runs/fresh-pred.json").read_text())
    y = np.array([[float(r[t]) for t in tasks] for r in b], dtype="float32") > d["cut"]
    ids = np.array([r["range"] for r in b])
    pred = {
        k: np.stack([r["pred"] for r in d["rows"] if r["method"] == k])
        for k in ("view", "rank3", "task", "single", "flipped", "private")
    }

    def scores(k, m):
        return np.stack([f1(y[m], p[m]) for p in pred[k]])

    out = {}
    for k in list(pred)[1:]:

        def delta(m, k=k):
            return scores("view", m) - scores(k, m)

        g = delta(ids != "")
        loo = [delta(ids != i).mean() for i in np.unique(ids)]
        out[k] = {
            "seed": g.mean(1).tolist(),
            "task": g.mean(0).tolist(),
            "loo": [min(loo), max(loo)],
        }
    return out


if __name__ == "__main__":
    Path("runs/audit.json").write_text(json.dumps(audit(), indent=2))
