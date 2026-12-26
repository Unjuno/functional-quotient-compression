"""Encode the registered single-instrument tasks once. All trainable heads share this cache."""

import argparse
from time import perf_counter

import torch
from bundle import forward, load, parity, released, restore, store
from contract import (
    ALL,
    LOCK,
    LOG,
    OPEN,
    RATIOS,
    TRAIN,
    WORK,
    D,
    allowed,
    check,
    read,
    setup,
    write,
)
from sampling import inputs, normalize


def cells(split):
    allowed(split)
    return [
        (s, r)
        for s in (ALL if split == "test" else TRAIN)
        for r in (RATIOS if split == "test" else D["known"])
    ]


def code(s, r):
    return f"{s}-{r}"


def process(model, s, r, x, days):
    return forward(model, s, normalize(x, r), days)


@torch.inference_mode()
def extract(split, dest=WORK, cache=WORK, resume=False):
    allowed(split)
    t = perf_counter()
    rec = read(LOG / "BACKBONE.json")["reduced"]
    net = restore(rec, cache)
    full = released()
    manifest = {}
    log = dest / (split + "-partial.json")
    if resume and log.is_file():
        status = read(log)
        assert status["backbone"] == rec and status["cells"] == [code(*k) for k in cells(split)]
        manifest = status["done"]
    latest = None
    for s, r in cells(split):
        allowed(split, s, r)
        name = code(s, r)
        if name in manifest:
            obj = manifest[name]["features"]
            check(dest / obj["file"], obj["sha256"], obj["bytes"])
            continue
        if latest != s:
            x, d = inputs(split, s, cache)
            latest = s
        cmp = parity(full, net, s, normalize(x[:2], r), None if d is None else d[:2])
        start = perf_counter()
        batches = []
        for a in range(0, len(x), 4):
            b = slice(a, a + 4)
            z = process(net, s, r, x[b], None if d is None else d[b])
            assert z.shape == (len(x[b]), 24, 24, 1536) and torch.isfinite(z).all()
            batches.append(z)
        elapsed = perf_counter() - start
        key = store(
            dest / f"features-{split}-{name}.st",
            {"features": torch.cat(batches)},
            split=split,
            sensor=s,
            ratio=r,
        )
        manifest[name] = {
            "features": key,
            "seconds": elapsed,
            "images": len(x),
            "tokens": len(x) * 24 * 24,
            "parity_examples": 2,
            "parity_max": cmp,
        }
        print(split, name, "seconds", round(elapsed, 2), "max", cmp, flush=True)
        if dest == WORK:
            write(
                log, {"backbone": rec, "cells": [code(*k) for k in cells(split)], "done": manifest}
            )
    assert set(manifest) == {code(*k) for k in cells(split)}
    return {"features": manifest, "wall_s_this_call": perf_counter() - t, "split": split}


def cached(split, s, r, dest=WORK):
    allowed(split, s, r)
    row = read(LOG / f"FEATURE_{split.upper()}.json")["features"][code(s, r)]
    data, meta = load(row["features"], dest)
    assert meta == {"split": split, "sensor": s, "ratio": r}
    return data["features"]


if __name__ == "__main__":
    setup()
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=["train", "dev", "development"])
    action = parser.parse_args().split
    if OPEN.exists() or LOCK.exists():
        raise RuntimeError("frozen")
    for split in ["train", "dev"] if action == "development" else [action]:
        result = extract(split)
        write(LOG / f"FEATURE_{split.upper()}.json", result)
