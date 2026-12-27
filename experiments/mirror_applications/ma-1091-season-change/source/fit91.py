import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from get90 import root
from safetensors.torch import load, save

methods = ["native", "bias", "gate", "rank2", "private", "calendar", "view", "shift"]


def data(stage):
    a = json.loads(Path("runs/" + stage + ".json").read_text())
    x = np.load(root / (stage + "91.npy"))
    assert hashlib.sha256(x.tobytes()).hexdigest() == a["features"]
    q = torch.tensor(
        [[(int(r[t][5:7]) - 1) // 3 for t in ("before", "after")] for r in a["rows"]]
    )
    return torch.tensor(x), q, torch.tensor([r["y"] for r in a["rows"]]).float()


def init(k):
    w = torch.randn(192) * 0.01
    p = {"w": w, "b": torch.zeros(1)}
    if k == "private":
        p = {"w": w.repeat(16, 1), "b": torch.zeros(16)}
    if k in ("gate", "view"):
        p["m"] = torch.zeros(4, 96)
    if k == "rank2":
        p.update(u=torch.randn(192, 2) * 0.01, m=torch.zeros(16, 2))
    if k == "bias":
        p["m"] = torch.zeros(16)
    if k == "calendar":
        p = {"m": torch.zeros(16)}
    return {n: t.requires_grad_() for n, t in p.items()}


def predict(k, p, x, q):
    if k == "shift":
        q = (q + 2) % 4
    j = q[:, 0] * 4 + q[:, 1]
    if k == "calendar":
        return p["m"][j]
    x = (x - p["mu"]) / p["sd"]
    if k in ["view", "gate", "shift"]:
        a = p["m"][q]
        z = x.reshape(-1, 2, 96, 2)
        if k == "gate":
            z = z * (1 + a[..., None])
        else:
            u, v = z.unbind(-1)
            s, c = a.sin(), a.cos()
            z = torch.stack([u * c - v * s, u * s + v * c], -1)
        x = z.flatten(2)
    d = (x[:, 0] - x[:, 1]).abs()
    if k == "private":
        return (d * p["w"][j]).sum(1) + p["b"][j]
    out = d @ p["w"] + p["b"]
    if k == "rank2":
        out = out + ((d @ p["u"]) * p["m"][j]).sum(1)
    if k == "bias":
        out = out + p["m"][j]
    return out


def run(test):
    torch.set_num_threads(3)
    x, q, y = data("dev")
    stage = "fresh" if test else "dev"
    z, t, _ = data(stage)
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clamp_min(1e-5)
    rows = []
    for seed in [91, 191, 291] if test else [91]:
        for k in methods:
            if k != "shift":
                torch.manual_seed(seed)
                p = init(k)
                opt = torch.optim.AdamW(p.values(), lr=0.005)
                if k != "calendar":
                    p.update(mu=mu, sd=sd)
                start = time.perf_counter()
                for _ in range(80):
                    opt.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        predict(k, p, x, q), y, pos_weight=(1 - y).sum() / y.sum()
                    )
                    loss.backward()
                    opt.step()
                fit = time.perf_counter() - start
            with torch.no_grad():
                b = save(
                    p,
                    metadata={
                        "method": k,
                        "spec": "calendar quarter ordered; logit >0",
                    },
                )
                d = load(b)
                l = predict(k, d, z, t)
                assert torch.equal(l, predict(k, p, z, t)) and l.isfinite().all()
                start = time.perf_counter()
                for _ in range(30):
                    predict(k, d, z, t)
                rows.append(
                    {
                        "method": k,
                        "seed": seed,
                        "seconds": (time.perf_counter() - start) / 30,
                        "fit": fit if k != "shift" else 0,
                        "bytes": len(b),
                        "sha": hashlib.sha256(b).hexdigest(),
                        "pred": (l > 0).int().tolist(),
                    }
                )
    Path("runs/" + stage + "-heads.json").write_text(json.dumps(rows))


if __name__ == "__main__":
    run(sys.argv[1] == "fresh")
