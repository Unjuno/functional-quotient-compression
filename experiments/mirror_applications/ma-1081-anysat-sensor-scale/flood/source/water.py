"""Binary metrics and the identical site shuffles for all training runs."""

from statistics import mean
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from contract import read, sha, write
from events import inputs
from frozen import ALL, ALT, DEV, LOG, SEEDS, TAGS, WORK, cells, developing, init
from heads import highpass
from readout import LOCAL, Probe, optimizer, save_policy
from representation import features, key


def count(y, hat):
    assert hat.shape == y.shape and y.ndim == 3
    use = y >= 0
    ids = torch.arange(len(y))[:, None, None] * 4
    ix = (2 * y + hat.long() + ids)[use]
    return torch.bincount(ix, minlength=4 * len(y)).view(-1, 2, 2).numpy()


def stats(cm):
    h = cm.diagonal(axis1=-1, axis2=-2)
    tot = cm.sum(-1) + cm.sum(-2)
    union = tot - h
    n = (union > 0).sum(-1).clip(min=1)
    iou = h / np.maximum(1, union)
    f1 = (2 * h / np.maximum(1, tot)).sum(-1) / n
    return iou.sum(-1) / n, iou[..., 1], f1


def facts(cm):
    m, w, f = stats(cm)
    return {"miou": float(m), "water_iou": float(w), "macro_f1": float(f), "valid": int(cm.sum())}


def design(split):
    if split not in {"train", "dev"}:
        raise ValueError("test events unavailable to fitting")
    data = inputs(split, read(LOG / "PREPARE.json")["media"][split])
    x = {c: features(split, *c) for c in cells(split)}
    dx = {k: torch.cat([highpass(a) for a in z.split(4)]) for k, z in x.items()}
    return data["y"], x, dx


@torch.no_grad()
def evaluate(probe, dev):
    y, x, _ = dev
    out = {}
    for (s, r), z in x.items():
        yhat = torch.cat([probe(q, s, r) >= 0 for q in z.split(4)])
        cm = count(y, yhat)
        out[key(s, r)] = {**facts(cm.sum(0)), "pred": sha(yhat.byte().numpy().tobytes())}
    return {"mean": mean(k["miou"] for k in out.values()), "cells": out}


def train(tag, seed, design, epochs, dev=None, choose=False):
    y, x, dx = design
    torch.manual_seed(seed)
    gen = np.random.default_rng(seed)
    probe = Probe(tag, seed)
    opt = optimizer(probe)
    history = []
    orders = []
    scores = {}
    steps = 0
    clock = 0.0
    valid = int((y >= 0).sum())
    for epoch in range(1, epochs + 1):
        t = perf_counter()
        perm = gen.permutation(len(y))
        orders.append(perm.astype("<i8").tobytes())
        loss = 0.0
        for j in range(0, len(y), 8):
            idx = torch.from_numpy(perm[j : j + 8])
            labels = y[idx]
            mask = labels >= 0
            normalizer = max(1, int(mask.sum()) * len(x))
            target = labels[mask].float()
            opt.zero_grad(set_to_none=True)
            for c, v in x.items():
                z = probe(v[idx], *c, dx=dx[c][idx] if tag in LOCAL else None)
                b = F.binary_cross_entropy_with_logits(z[mask], target, reduction="sum")
                (b / normalizer).backward()
                loss += float(b.detach())
            opt.step()
            steps += 1
        clock += perf_counter() - t
        history.append(loss / (valid * len(x)))
        if dev is not None and ((choose and epoch in (4, 8, 16)) or epoch == epochs):
            scores[str(epoch)] = evaluate(probe, dev)
    assert np.isfinite(history).all()
    return probe.eval(), {
        "seed": seed,
        "epochs": epochs,
        "images": len(y) * len(x) * epochs,
        "updates": steps,
        "valid_pixels": valid * len(x) * epochs,
        "order": sha(b"".join(orders)),
        "loss": history,
        "dev": scores,
        "optimization_s": clock,
    }


def run(dest=WORK):
    t = perf_counter()
    trainset = design("train")
    dev = design("dev")
    _, native = train("native", DEV, trainset, 16, dev, True)
    curve = native["dev"]
    epochs = int(max(curve, key=lambda k: curve[k]["mean"]))
    development = {"native": native}
    print("selection", {k: v["mean"] for k, v in curve.items()}, epochs, flush=True)
    for tag in TAGS[1:]:
        _, rec = train(tag, DEV, trainset, epochs, dev)
        print("development", tag, round(rec["dev"][str(epochs)]["mean"], 6), flush=True)
        development[tag] = rec
    result = {}
    for seed in SEEDS:
        records = {}
        policies = {}
        for tag in TAGS:
            head, record = train(tag, seed, trainset, epochs)
            records[tag] = record
            for name in [tag] + [k for k, v in ALT.items() if v == tag]:
                policies[name] = save_policy(head, name, seed, dest)
            print(seed, tag, round(record["optimization_s"], 2), policies[tag]["bytes"], flush=True)
        assert set(policies) == set(ALL)
        assert len({x["order"] for x in records.values()}) == 1
        result[str(seed)] = {"training": records, "policies": policies}
    return {
        "epochs": epochs,
        "dev_seed": DEV,
        "development": development,
        "final": result,
        "wall_s": perf_counter() - t,
    }


if __name__ == "__main__":
    init()
    developing()
    dest = LOG / "FIT.json"
    assert not dest.is_file()
    write(dest, run())
