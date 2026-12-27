import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from index import root, tasks
from safetensors.torch import load, save

methods = ["pooled", "task", "private", "gate", "rank3", "single", "view", "flipped"]


def data(stage):
    rows = list(csv.DictReader(Path("runs/" + stage + ".csv").read_text().splitlines()))
    blob = (root / (stage + "86.st")).read_bytes()
    start = time.perf_counter()
    for _ in range(100):
        d = load(blob)
        r = (d["xy"][:, 0] >= 1300).long()
    wall = (time.perf_counter() - start) / 100
    assert [f"E{x:04d}N{y:04d}" for x, y in d["xy"].tolist()] == [a["id"] for a in rows]
    return (
        d["mean"],
        r,
        torch.tensor([[float(a[t]) for t in tasks] for a in rows]),
        len(blob),
        wall,
    )


def init(k):
    w = torch.randn(64) * 0.01
    p = {"w": w, "b": torch.zeros(4)}
    if k == "task":
        p["w"] = w.repeat(4, 1)
    if k == "private":
        p = {"w": w.repeat(2, 4, 1), "b": torch.zeros(2, 4)}
    if k == "rank3":
        p = {
            "u": torch.randn(64, 3) * 0.01,
            "v": torch.randn(4, 3) * 0.01,
            "b": torch.zeros(4),
        }
    if k in ("single", "view", "gate"):
        p["m"] = torch.zeros(4 if k == "single" else 6, 32)
    return {n: t.requires_grad_() for n, t in p.items()}


def pred(k, p, x, r):
    b = p["b"]
    if k == "rank3":
        return x @ p["u"] @ p["v"].T + b
    w = p["w"]
    if k == "pooled":
        return (x @ w)[:, None] + b
    if k == "task":
        return x @ w.T + b
    if k == "private":
        return (x[:, None, :] * w[r]).sum(-1) + b[r]
    m = p["m"]
    if k == "flipped":
        r = 1 - r
    a = m[:4][None] if k == "single" else m[:4][None] + m[4 + r][:, None]
    z = x.reshape(-1, 1, 32, 2)
    if k == "gate":
        h = z * (1 + a[..., None])
    else:
        u, v = z.unbind(-1)
        c, t = a.cos(), a.sin()
        h = torch.stack((u * c - v * t, u * t + v * c), -1)
    return h.flatten(2) @ w + b


def run(test):
    torch.set_num_threads(1)
    x, r, y, _, _ = data("dev")
    stage = "fresh" if test else "dev"
    z, s, g, size, wall = data(stage)
    mu = x.mean(0)
    sd = x.std(0).clamp_min(1e-6)
    cut = y.median(0).values
    x = (x - mu) / sd
    rows = []
    for seed in [86, 186, 286] if test else [86]:
        for k in methods:
            if k != "flipped":
                torch.manual_seed(seed)
                p = init(k)
                opt = torch.optim.AdamW(p.values(), lr=0.01, weight_decay=0.01)
                start = time.perf_counter()
                for _ in range(150):
                    opt.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        pred(k, p, x, r), (y > cut).float()
                    )
                    loss.backward()
                    opt.step()
                fit = time.perf_counter() - start
            with torch.no_grad():
                blob = save(
                    dict(p, mu=mu, sd=sd, cut=cut),
                    metadata={
                        "method": k,
                        "tasks": ",".join(tasks),
                        "rule": "x>=1300; logits>0",
                    },
                )
                d = load(blob)

                def call():
                    return pred(k, d, (z - d["mu"]) / d["sd"], s)

                logits = call()
                assert (
                    torch.equal(logits, pred(k, p, (z - mu) / sd, s))
                    and logits.isfinite().all()
                )
                start = time.perf_counter()
                for _ in range(100):
                    call()
                rows.append(
                    {
                        "method": k,
                        "seed": seed,
                        "head": len(blob),
                        "sha": hashlib.sha256(blob).hexdigest(),
                        "seconds": (time.perf_counter() - start) / 100,
                        "fit": fit if k != "flipped" else 0,
                        "pred": (logits > 0).int().tolist(),
                    }
                )
    Path("runs/" + stage + "-pred.json").write_text(
        json.dumps({"cut": cut.tolist(), "index": size, "read_s": wall, "rows": rows})
    )


if __name__ == "__main__":
    run(sys.argv[1] == "fresh")
