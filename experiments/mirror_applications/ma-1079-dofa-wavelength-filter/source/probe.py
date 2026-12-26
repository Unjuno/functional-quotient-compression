"""Centered ridge readout. Fit once per seed on native train features, then freeze."""
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
from time import perf_counter

from common import P, WORK, check, dump, read


def subsample(labels, seed):
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(labels.numpy() == i) for i in range(10)]
    return np.concatenate([rng.choice(g, int(len(g)*.8), replace=False) for g in groups])


def fit(x, y, alpha, seed):
    start = perf_counter()
    indices = subsample(y, seed)
    X = x[indices].double()
    Y = F.one_hot(y[indices], 10).double()
    mx, my = X.mean(0), Y.mean(0)
    X, Y = X-mx, Y-my
    gram = X.T @ X
    gram.diagonal().add_(alpha*len(X))
    w = torch.linalg.solve(gram, X.T @ Y)
    return {"weight": w.T.float(), "bias": (my-mx @ w).float()}, dict(
        examples=len(indices), seed=seed, regularization=alpha, fit_s=perf_counter()-start,
        subset_sha256=hashlib.sha256(indices.astype("<i8").tobytes()).hexdigest())


def scores(data, head):
    return F.linear(data, head["weight"], head["bias"])


def metrics(logits, y):
    p = logits.argmax(1)
    cm = torch.bincount(10*y+p, minlength=100).view(10, 10).double()
    tp = cm.diagonal()
    recall = tp/cm.sum(1).clamp_min(1)
    f1 = 2*tp/(cm.sum(0)+cm.sum(1)).clamp_min(1)
    mse = (logits.double()-F.one_hot(y, 10)).square().sum(1).mean()
    return dict(accuracy=float(tp.sum()/len(y)), macro_f1=float(f1.mean()),
                recall=recall.tolist(), mse=float(mse), confusion=cm.long().tolist())


def load_features(rec, base):
    t = read(check(base / rec["file"], rec["sha256"]))[0]
    return t["x"], t["y"]


def select_probe(manifest):
    x, y = load_features(manifest["features"]["train"], WORK)
    v, labels = load_features(manifest["features"]["val"], WORK)
    grid = []
    for a in (0.001, 0.01, 0.1):
        rows = []
        for seed in P["development"]["worlds_or_seeds"]:
            head, stats = fit(x, y, a, seed)
            val = metrics(scores(v, head), labels)
            rows.append({**stats, **{k: val[k] for k in ["accuracy", "macro_f1", "mse"]}})
        grid.append(dict(alpha=a, seeds=rows, accuracy=np.mean([r["accuracy"] for r in rows]),
                         mse=np.mean([r["mse"] for r in rows])))
    return max(grid, key=lambda r: (r["accuracy"], -r["mse"], r["alpha"]))["alpha"], grid


def export_heads(manifest, alpha, dest):
    x, y = load_features(manifest["features"]["train"], dest)
    heads = {}
    for seed in P["fresh"]["worlds_or_seeds"]:
        head, facts = fit(x, y, alpha, seed)
        heads[str(seed)] = {**dump(dest / f"head-{seed}.st", head, predictor="affine", outputs=10),
                            **facts}
    return heads
