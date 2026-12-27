import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from data import cache, rows
from safetensors.torch import load, save

methods = "native bias gate rank3 private quarter sensor view wrong".split()


def design(test):
    a = rows(test)
    z = torch.load(cache / ("fresh.pt" if test else "dev.pt"), weights_only=True)
    return (
        z,
        torch.tensor([(int(r["month"]) - 1) // 3 for r in a]),
        torch.tensor([int(r["Satellite"] == "S30") for r in a]),
        torch.tensor([float(r["GPP"]) for r in a]),
    )


def init(k):
    p = {"w": torch.randn(192) * 0.01, "b": torch.zeros(1)}
    if k == "private":
        p = {"w": p["w"].repeat(8, 1), "b": torch.zeros(8)}
    if k == "bias":
        p["m"] = torch.zeros(6)
    if k == "rank3":
        p.update(u=torch.randn(192, 3) * 0.01, m=torch.zeros(6, 3))
    if k in ["quarter", "sensor", "view", "gate"]:
        p["m"] = torch.zeros({"quarter": 4, "sensor": 2}.get(k, 6), 96)
    return {n: v.requires_grad_() for n, v in p.items()}


def predict(k, p, x, q, s):
    w, b = p["w"], p["b"]
    if k == "private":
        return (x * w[q * 2 + s]).sum(1) + b[q * 2 + s]
    if k == "native":
        return x @ w + b
    if k == "wrong":
        q, s = (q + 2) % 4, 1 - s
    m = p["m"]
    a = m[q] if k == "quarter" else m[s] if k == "sensor" else m[q] + m[4 + s]
    if k == "bias":
        return x @ w + b + a
    if k == "rank3":
        return x @ w + b + (x @ p["u"] * a).sum(1)
    h = x.reshape(-1, 96, 2)
    if k == "gate":
        y = h * (1 + a[:, :, None])
    else:
        u, v = h.unbind(2)
        c, t = a.cos(), a.sin()
        y = torch.stack([u * c - v * t, u * t + v * c], 2)
    return y.flatten(1) @ w + b


def main(test):
    torch.set_num_threads(1)
    z, q, s, g = design(False)
    mu = z.mean(0)
    sd = z.std(0).clamp_min(1e-5)
    cut = g.median()
    x = (z - mu) / sd
    f, r, t, y = design(test)
    stage = "fresh" if test else "dev"
    results = []
    for seed in [85, 185, 285] if test else [85]:
        for k in methods:
            if k != "wrong":
                torch.manual_seed(seed)
                p = init(k)
                opt = torch.optim.AdamW(p.values(), lr=0.003, weight_decay=0.01)
                start = time.perf_counter()
                for _ in range(100):
                    opt.zero_grad()
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(
                        predict(k, p, x, q, s), (g > cut).float()
                    )
                    loss.backward()
                    opt.step()
                fit = time.perf_counter() - start
            with torch.no_grad():
                blob = save(
                    dict(p, mu=mu, sd=sd, cut=cut.reshape(1)),
                    metadata={
                        "method": k,
                        "address": "calendar quarter 0-3; S30=1 L30=0; logits>0",
                    },
                )
                d = load(blob)

                def replay():
                    return predict(k, d, (f - d["mu"]) / d["sd"], r, t)

                logits = replay()
                assert (
                    torch.equal(logits, predict(k, p, (f - mu) / sd, r, t))
                    and logits.isfinite().all()
                )
                start = time.perf_counter()
                for _ in range(200):
                    replay()
                results.append(
                    {
                        "seed": seed,
                        "method": k,
                        "head_bytes": len(blob),
                        "sha": hashlib.sha256(blob).hexdigest(),
                        "fit": fit if k != "wrong" else 0,
                        "head_s": (time.perf_counter() - start) / 200,
                        "logits": logits.tolist(),
                    }
                )
    Path("runs/" + stage + "-heads.json").write_text(
        json.dumps({"cut": cut.item(), "results": results})
    )
    with open("runs/" + stage + "-sites.csv", "w") as fp:
        w = csv.writer(fp, lineterminator="\n")
        w.writerow(["chip", "site", "year", "zone", "q", "s", "label"])
        for i, a in enumerate(rows(test)):
            w.writerow(
                [
                    a["Chip"],
                    a["SITE_ID"],
                    a["year"],
                    a["TILE_ID_x"][1:3],
                    int(r[i]),
                    int(t[i]),
                    int(y[i] > cut),
                ]
            )


if __name__ == "__main__":
    main(sys.argv[1] == "fresh")
