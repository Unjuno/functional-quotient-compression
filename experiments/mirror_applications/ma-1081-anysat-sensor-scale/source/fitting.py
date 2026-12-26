"""Dev-only common epoch selection and pre-opening fits for each seed."""

from statistics import mean
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from contract import DEV, LOCK, LOG, OPEN, SEEDS, TAGS, WORK, read, setup, sha, write
from encode import cached, cells, code
from heads import ALT, LOCAL, Head, highpass, optimizer, save_head
from sampling import truth
from score import facts, predict


def load_train(split):
    if split not in {"train", "dev"}:
        raise ValueError("no test fitting")
    y = truth(split)[0]
    data = {cell: cached(split, *cell) for cell in cells(split)}
    # Deterministic shared scratch. The inference-time contrast is recomputed and timed.
    detail = {key: torch.cat([highpass(a) for a in x.split(4)]) for key, x in data.items()}
    return y, data, detail


def evaluate(head, dev):
    y, x, dx = dev
    records = {}
    for (s, r), features in x.items():
        cm, h = predict(head, head.tag, s, r, features, y, dx[s, r] if head.tag in LOCAL else None)
        records[code(s, r)] = {**facts(cm.sum(0)), "pred_sha256": h}
    return {"cells": records, "mean": mean(v["miou"] for v in records.values())}


def train_model(tag, seed, train, epochs, dev=None, selected=None):
    y, x, dx = train
    torch.manual_seed(seed)
    g = np.random.default_rng(seed)
    net = Head(tag, seed)
    opt = optimizer(net)
    curves = {}
    orders = []
    nstep = 0
    losses = []
    valid = int((y >= 0).sum())
    best = (-1, None, None)
    clock = 0.0
    for ep in range(1, epochs + 1):
        t = perf_counter()
        ids = g.permutation(len(y))
        orders.append(ids.astype("<i8").tobytes())
        ce = 0.0
        for a in range(0, len(y), 6):
            idx = torch.from_numpy(ids[a : a + 6])
            opt.zero_grad(set_to_none=True)
            labels = y[idx].reshape(-1)
            denom = max(1, int((labels >= 0).sum()) * len(x))
            for cell, inputs in x.items():
                out = net(inputs[idx], *cell, residual=dx[cell][idx] if tag in LOCAL else None)
                raw = F.cross_entropy(out.reshape(-1, 5), labels, ignore_index=-1, reduction="sum")
                (raw / denom).backward()
                ce += float(raw.detach())
            opt.step()
            nstep += 1
        clock += perf_counter() - t
        losses.append(ce / (valid * len(x)))
        if dev is not None and ep in ([6, 12, 24] if selected is None else [selected]):
            rec = evaluate(net, dev)
            curves[str(ep)] = rec
            if rec["mean"] > best[0]:
                best = (
                    rec["mean"],
                    ep,
                    {k: v.detach().clone() for k, v in net.state_dict().items()},
                )
    assert np.isfinite(losses).all()
    if dev is not None and selected is None:
        net.load_state_dict(best[2], strict=True)
    return net.eval(), {
        "seed": seed,
        "epochs": epochs,
        "steps": nstep,
        "images": len(y) * len(x) * epochs,
        "valid_token_exposures": valid * epochs * len(x),
        "order": sha(b"".join(orders)),
        "loss_history": losses,
        "dev": curves,
        "best_epoch": best[1],
        "optimization_s": clock,
    }


def final_models(train, epochs, dest=WORK):
    results = {}
    for seed in SEEDS:
        records, artifacts = {}, {}
        for tag in TAGS:
            net, items = train_model(tag, seed, train, epochs)
            records[tag] = items
            for p in [tag] + [k for k, v in ALT.items() if v == tag]:
                artifacts[p] = save_head(net, p, seed, dest)
            print(
                seed,
                tag,
                "s",
                round(items["optimization_s"], 2),
                "bytes",
                artifacts[tag]["bytes"],
                flush=True,
            )
        assert len({x["order"] for x in records.values()}) == 1
        results[str(seed)] = {"training": records, "artifacts": artifacts}
    return results


def fit(dest=WORK):
    start = perf_counter()
    train = load_train("train")
    dev = load_train("dev")
    prep = perf_counter() - start
    _, rec = train_model("native", DEV, train, 24, dev)
    epochs = rec["best_epoch"]
    table = {"native": rec}
    print(
        "native epoch selection",
        [(k, v["mean"]) for k, v in rec["dev"].items()],
        "choose",
        epochs,
        flush=True,
    )
    for tag in TAGS[1:]:
        _, measurement = train_model(tag, DEV, train, epochs, dev, epochs)
        table[tag] = measurement
        print("dev", tag, round(measurement["dev"][str(epochs)]["mean"], 6), flush=True)
    results = final_models(train, epochs, dest)
    return {
        "selection_seed": DEV,
        "epochs": epochs,
        "development": table,
        "final": results,
        "prepare_s": prep,
        "wall_s": perf_counter() - start,
    }


if __name__ == "__main__":
    setup()
    if OPEN.exists() or LOCK.exists():
        raise RuntimeError("frozen")
    if (LOG / "FIT.json").exists():
        raise RuntimeError("fits already saved")
    result = fit()
    assert read(LOG / "BACKBONE.json")["synthetic_parity"] == {"s1": 0.0, "s2": 0.0, "spot": 0.0}
    write(LOG / "FIT.json", result)
