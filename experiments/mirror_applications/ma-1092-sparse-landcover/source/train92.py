import hashlib
import json
import os
import sys
import time
from pathlib import Path

import torch
from safetensors.torch import load, save

pairs = [(1, 3), (8, 7), (0, 6), (2, 5), (4, 9)]
methods = ["independent", "bias", "gate", "lora", "centroid", "view", "wrong"]


def data(stage):
    d = json.loads(Path("runs/" + stage + ".json").read_text())
    p = Path(os.environ["EO"]) / (stage + "92.pt")
    assert hashlib.sha256(p.read_bytes()).hexdigest() == d["sha"]
    return torch.load(p, weights_only=True), torch.tensor(d["labels"])


def select(y, pair, n, seed):
    ix = []
    for c in pair:
        ids = torch.where(y == c)[0]
        ix.append(
            ids[
                torch.randperm(
                    len(ids), generator=torch.Generator().manual_seed(seed * 100 + c)
                )[:n]
            ]
        )
    i = torch.cat(ix)
    return i, (y[i] == pair[0]).float()


def logit(k, d, w, x):
    if k in ["independent", "centroid"]:
        return x @ d["w"] + d["b"]
    if k == "lora":
        return x @ w + (x @ d["u"]) * d["scale"] + d["b"]
    if k == "bias":
        return x @ w + d["b"]
    a = d["m"]
    z = x.reshape(-1, 384, 2)
    if k == "gate":
        z = z * (1 + a[:, None])
    else:
        l, r = z.unbind(-1)
        c, s = a.cos(), a.sin()
        z = torch.stack([l * c - r * s, l * s + r * c], -1)
    return z.flatten(1) @ w + d["b"]


def fit(k, w, x, y):
    p = {"b": torch.zeros(1)}
    if k == "centroid":
        a, b = x[y == 1].mean(0), x[y == 0].mean(0)
        return {"w": a - b, "b": ((b @ b - a @ a) / 2).reshape(1)}
    if k == "independent":
        p["w"] = torch.zeros(768)
    if k == "lora":
        p.update(u=torch.zeros(768), scale=torch.ones(1))
    if k in ("gate", "view"):
        p["m"] = torch.zeros(384)
    for v in p.values():
        v.requires_grad_()
    opt = torch.optim.AdamW(p.values(), lr=0.01)
    for _ in range(80):
        opt.zero_grad()
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logit(k, p, w, x), y
        )
        loss.backward()
        opt.step()
    return {n: v.detach() for n, v in p.items()}


def pack(k, common, heads):
    state = dict(common)
    if k in ["independent", "centroid"]:
        state.pop("shared")
    for i, d in enumerate(heads):
        for n, v in d.items():
            state[str(i) + n] = v
    return save(
        state,
        metadata={
            "spec": json.dumps(
                [
                    k,
                    pairs[: len(heads)],
                    "first positive; logit>0; MA1079 train nm 665 560 490 740 783 842 1610 2190",
                ]
            )
        },
    )


def call(k, d, i, x):
    if k == "wrong" and i >= 2:
        i = 2 + (i - 1) % 3
    return logit(
        k,
        {n[1:]: v for n, v in d.items() if n.startswith(str(i))},
        d.get("shared"),
        (x - d["mu"]) / d["sd"],
    )


def main(test):
    torch.set_num_threads(1)
    x, y = data("dev")
    stage = "fresh" if test else "dev"
    z, t = data(stage)
    ii, v = zip(*(select(y, p, 40, 92) for p in pairs[:2]))
    u = x[torch.cat(ii)]
    mu = u.mean(0)
    sd = u.std(0).clamp_min(0.0001)
    x = (x - mu) / sd
    start = time.perf_counter()
    w = fit("independent", None, x[torch.cat(ii)], torch.cat(v))["w"]
    base_s = time.perf_counter() - start
    common = {"mu": mu, "sd": sd, "shared": w}
    rows = []
    for k in methods:
        policy = "view" if k == "wrong" else k
        old = [fit(policy, w, x[i], a) for i, a in zip(ii, v)]
        small = pack(k, common, old)
        for seed in [92, 192, 292, 392, 492] if test else [92]:
            for n in [4, 16]:
                chosen = [select(y, p, n, seed) for p in pairs[2:]]
                start = time.perf_counter()
                heads = old + [fit(policy, w, x[i], a) for i, a in chosen]
                elapsed = time.perf_counter() - start
                large = pack(k, common, heads)
                d = load(large)
                evalx = [z[(t == a) | (t == b)] for a, b in pairs]
                start = time.perf_counter()
                for _ in range(10):
                    pred = [call(k, d, i, b) > 0 for i, b in enumerate(evalx)]
                wall = (time.perf_counter() - start) / 10
                for i in range(2):
                    assert torch.equal(pred[i], call(k, load(small), i, evalx[i]) > 0)
                rows.append(
                    {
                        "method": k,
                        "seed": seed,
                        "shots": n,
                        "base": len(small),
                        "total": len(large),
                        "sha": hashlib.sha256(large).hexdigest(),
                        "fit_s": elapsed,
                        "wall": wall,
                        "indices": [i.tolist() for i, a in chosen],
                        "pred": [p.int().tolist() for p in pred],
                    }
                )
    Path("runs/" + stage + "-pred.json").write_text(
        json.dumps({"shared_s": base_s, "rows": rows})
    )


if __name__ == "__main__":
    main(sys.argv[1] == "fresh")
