import hashlib
import json
import sys
import time
from pathlib import Path

import torch
from features87 import CACHE, P, digest, fresh, train
from safetensors.torch import load, save

methods = ["native", "joint", "mask", "gate", "rank4", "bank", "view", "wrong", "cal"]


def codes(ms):
    return torch.tensor(
        [[int(str(j) in m) for j in range(8)] for m in ms], dtype=torch.float32
    )


def data(tag, ms, log):
    x = []
    for m in ms:
        f = CACHE / f"87-{tag}-{m}.pt"
        assert digest(f) == log[tag]["masks"][m]["sha"]
        x.append(torch.load(f, weights_only=True))
    return torch.stack(x), torch.tensor(log[tag]["labels"])


def init(k, n):
    w = torch.randn(768, 10) * 0.005
    p = {"w": w, "b": torch.zeros(10)}
    if k in ["bank", "cal"]:
        p = {"w": w.repeat(n, 1, 1), "b": torch.zeros(n, 1, 10)}
    if k in ["gate", "view"]:
        p["m"] = torch.zeros(8, 384)
    if k == "mask":
        p["m"] = torch.zeros(8, 10)
    if k == "rank4":
        p.update(u=torch.randn(768, 4) * 0.01, v=torch.zeros(8, 40))
    return {a: b.requires_grad_() for a, b in p.items()}


def pred(k, p, x, c):
    if k in ["bank", "cal"]:
        i = torch.cdist(c, p["catalog"], p=1).argmin(1)
        return x @ p["w"][i] + p["b"][i]
    if k == "mask":
        return x @ p["w"] + p["b"] + (c @ p["m"])[:, None]
    if k == "rank4":
        return x @ p["w"] + p["b"] + (x @ p["u"]) @ (c @ p["v"]).reshape(-1, 4, 10)
    if k in ["gate", "view", "wrong"]:
        if k == "wrong":
            c = c.roll(1, 1)
        a = (c @ p["m"])[:, None, :]
        z = x.reshape(*x.shape[:2], 384, 2)
        if k == "gate":
            z = z * (1 + a[..., None])
        else:
            u, v = z.unbind(-1)
            t, b = a.sin(), a.cos()
            z = torch.stack([u * b - v * t, u * t + v * b], -1)
        x = z.flatten(2)
    return x @ p["w"] + p["b"]


def run(test):
    torch.set_num_threads(3)
    log = json.loads(Path("runs/dev.json").read_text())
    x, y = data("train", train, log)
    mu = x.mean((0, 1))
    sd = x.std((0, 1)).clamp_min(0.0001)
    if test:
        log = json.loads(Path("runs/fresh.json").read_text())
        cal, cy = data("cal", fresh, log)
        assert torch.equal(y, cy)
        z, _ = data("fresh", fresh, log)
    else:
        z = x
    ms = fresh if test else train
    results = []
    for seed in [87, 187, 287] if test else [87]:
        for k in methods:
            if k == "cal" and not test:
                continue
            if k != "wrong":
                torch.manual_seed(seed)
                inp = cal if k == "cal" else x[:1] if k == "native" else x
                a = inp.mean((0, 1)) if k == "native" else mu
                b = inp.std((0, 1)).clamp_min(0.0001) if k == "native" else sd
                inp = (inp - a) / b
                c = codes(fresh if k == "cal" else train[: len(inp)])
                p = init(k, len(inp))
                opt = torch.optim.AdamW(p.values(), lr=0.003)
                p["catalog"] = c
                start = time.perf_counter()
                for _ in range(60):
                    opt.zero_grad()
                    loss = torch.nn.functional.cross_entropy(
                        pred(k, p, inp, c).flatten(0, 1), y.repeat(len(inp))
                    )
                    loss.backward()
                    opt.step()
                fit = time.perf_counter() - start
            with torch.no_grad():
                blob = save(
                    dict(p, mu=a, sd=b),
                    metadata={
                        "method": k,
                        "order": ",".join(P["data"]["train"]),
                        "address": "1=absent; bank nearest L1 first",
                    },
                )
                d = load(blob)
                q = codes(ms)

                def call():
                    return pred(k, d, (z - d["mu"]) / d["sd"], q)

                logits = call()
                torch.testing.assert_close(
                    logits, pred(k, p, (z - a) / b, q), rtol=0, atol=0
                )
                start = time.perf_counter()
                for _ in range(20):
                    call()
                results.append(
                    {
                        "method": k,
                        "seed": seed,
                        "head": len(blob),
                        "sha": hashlib.sha256(blob).hexdigest(),
                        "fit": fit if k != "wrong" else 0,
                        "seconds": (time.perf_counter() - start) / 20,
                        "pred": logits.argmax(-1).tolist(),
                    }
                )
                print(seed, k, len(blob), flush=True)
    Path("runs/" + ("fresh" if test else "dev") + "-heads.json").write_text(
        json.dumps(results)
    )


if __name__ == "__main__":
    run(sys.argv[1] == "fresh")
