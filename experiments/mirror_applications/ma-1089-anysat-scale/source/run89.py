import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from bundle import forward, restore
from contract import LOG, TRAIN, read, setup
from safetensors.torch import load, save
from sampling import block, inputs, normalize, truth
from score import counts

methods = [
    "native",
    "diag",
    "block",
    "pooled",
    "fixed",
    "swapped",
    "inverse",
    "full",
    "view",
]


def rotation(g):
    u, _, v = torch.linalg.svd(g)
    return u @ v


def blocks(g):
    return torch.stack([g[i : i + 16, i : i + 16] for i in range(0, 768, 16)])


def ridge(g, h):
    return torch.linalg.solve(
        g
        + 0.01
        * g.diagonal(dim1=-2, dim2=-1).mean(-1)[..., None, None]
        * torch.eye(g.shape[-1]),
        h,
    )


def transforms(grams):
    maps = {k: [] for k in ["diag", "block", "full", "view"]}
    for g, h in grams:
        maps["diag"].append(h.diag() / g.diag().clamp_min(1e-12))
        maps["block"].append(ridge(blocks(g), blocks(h)))
        maps["full"].append(ridge(g, h))
        maps["view"].append(rotation(blocks(h)))
    out = {k: torch.stack(v).float() for k, v in maps.items()}
    out["pooled"] = rotation(blocks(sum(h for g, h in grams))).float()[None]
    out["native"] = torch.empty(0)
    for k in ["fixed", "swapped", "inverse"]:
        out[k] = out["view"]
    return out


def operator(k, m, i, r):
    if k == "native" or r == 1:
        return None
    q = m[0 if k == "pooled" else 1 - i if k == "swapped" else i]
    if k == "inverse":
        q = q.mT
    if r == 4 and k != "fixed":
        q = q.square() if q.ndim == 1 else q @ q
    return q


def apply(z, q):
    if q is None:
        return z
    if q.ndim == 1:
        return z * q
    if q.ndim == 2:
        return z @ q
    return torch.einsum(
        "...bi,bij->...bj", z.reshape(*z.shape[:-1], 48, 16), q
    ).reshape_as(z)


def batch(net, s, x, t, q=None, capture=None):
    def hook(mod, args, z):
        if capture is not None:
            capture.append(z.reshape(-1, 768).clone())
        return apply(z, q)

    handle = getattr(net.model, "projector_" + s).register_forward_hook(hook)
    try:
        return forward(net, s, x, t)
    finally:
        handle.remove()


def train(net):
    grams = []
    features = []
    y, _ = truth("train")
    for s in TRAIN:
        x, t = inputs("train", s)
        a = []
        b = []
        zz = []
        for j in range(0, len(y), 4):
            u = x[j : j + 4]
            d = t[j : j + 4]
            zz.append(batch(net, s, normalize(u, 1), d, capture=a))
            batch(net, s, normalize(u, 2), d, capture=b)
        features.append(torch.cat(zz))
        l = torch.cat(b).double()
        h = torch.cat(a).double()
        grams.append((l.T @ l, l.T @ h))
        print("fit", s, flush=True)
    return transforms(grams), features, y


def head(features, y, seed):
    ids = np.random.default_rng(seed).choice(len(y), int(0.85 * len(y)), replace=False)
    mask = y[ids] >= 0
    labels = torch.nn.functional.one_hot(y[ids][mask].long(), 5).double().repeat(2, 1)
    x = torch.cat([z[ids][mask] for z in features]).double()
    mu = x.mean(0)
    x -= mu
    g = x.T @ x
    g.diagonal().add_(0.001 * len(x))
    w = torch.linalg.solve(g, x.T @ labels)
    return {"w": w.float().contiguous(), "b": (labels.mean(0) - mu @ w).float()}


def sha(b):
    return hashlib.sha256(b).hexdigest()


@torch.inference_mode()
def main(test):
    setup()
    info = read(LOG / "BACKBONE.json")["reduced"]
    net = restore(info)
    start = time.perf_counter()
    maps, features, y = train(net)
    heads = [head(features, y, seed) for seed in ([89, 189, 289] if test else [89])]
    del features
    split = "test" if test else "train"
    log = {"backbone": info, "fit_s": time.perf_counter() - start, "rows": []}
    y, _ = truth(split)
    if not test:
        y = y[:2]
    for i, s in enumerate(TRAIN):
        x, t = inputs(split, s)
        x = x[: len(y)]
        t = t[: len(y)]
        for r in [1, 3, 4] if test else [2]:
            u = normalize(x, r)
            err = float((block(x, r) - x).square().mean() / x.var())
            for k in methods if r > 1 else ["native"]:
                records = []
                for n, h in enumerate(heads):
                    blob = save(
                        dict(h, map=maps[k].contiguous()),
                        metadata={
                            "method": k,
                            "sensors": ",".join(TRAIN),
                            "scale": "1:I 2:1 3:1 4:2",
                            "labels": "5 argmax",
                        },
                    )
                    p = load(blob)
                    if n == 0:
                        start = time.perf_counter()
                        q = operator(k, p["map"], i, r)
                        z = torch.cat(
                            [
                                batch(net, s, u[j : j + 4], t[j : j + 4], q)
                                for j in range(0, len(y), 4)
                            ]
                        )
                        wall = time.perf_counter() - start
                        assert z.isfinite().all()
                    start = time.perf_counter()
                    pred = (z @ p["w"] + p["b"]).argmax(-1)
                    elapsed = time.perf_counter() - start
                    assert torch.equal(pred, (z @ h["w"] + h["b"]).argmax(-1))
                    records.append(
                        {
                            "seed": [89, 189, 289][n],
                            "bytes": len(blob),
                            "sha": sha(blob),
                            "head_s": elapsed,
                            "counts": counts(pred, y).tolist(),
                        }
                    )
                log["rows"].append(
                    {
                        "sensor": s,
                        "ratio": r,
                        "method": k,
                        "wall": wall,
                        "relative_mse": err,
                        "records": records,
                    }
                )
                print(s, r, k, wall, flush=True)
                path = Path("runs/" + ("fresh" if test else "dev") + ".json")
                path.write_text(json.dumps(log))


if __name__ == "__main__":
    main(sys.argv[1] == "fresh")
