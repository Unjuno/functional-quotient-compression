"""Charge two separate native-trained heads, then compare a single pooled or transfer head."""
from time import perf_counter
import math

import numpy as np
import torch
from torch.nn import functional as F

from common import check, get, dump, read, compact, digest
from shared import SPEC, TRACE, PAID, LISTS, paid
from probe import subsample, fit, scores, metrics

MODES = ("matched", "pooled", "source")


def pooling(features, indices, penalty):
    x = torch.cat([features[k][0][indices] for k in "CD"]).double()
    y = torch.cat([features[k][1][indices] for k in "CD"])
    t = F.one_hot(y, 10).double()
    mx, mt = x.mean(0), t.mean(0)
    x, t = x-mx, t-mt
    gram = x.T@x
    gram.diagonal().add_(penalty*len(x))
    w = torch.linalg.solve(gram, x.T@t)
    return dict(weight=w.T.float(), bias=(mt-mx@w).float())


def train_heads(base):
    dev = get(TRACE/"DEVELOPMENT.json")
    material, records, dispatch = {}, {}, {}
    features = {}
    for key in "CD":
        row = dev["features"]["train-"+key]
        data = read(check(base/row["file"], row["sha256"]))[0]
        features[key] = (data["x"], data["y"])
    assert torch.equal(features["C"][1], features["D"][1])
    selected = dev["selected"]
    penalty = math.sqrt(selected["C"]*selected["D"])
    for mode in MODES:
        p = base/(mode+"-dispatch.json")
        spec = {"bands": {k: SPEC["data"][k] for k in "CD"}, "type": mode,
                "head": {"C": 0, "D": int(mode=="matched")}, "lists_nm": LISTS}
        p.write_bytes(compact(spec).encode())
        dispatch[mode] = {"file": p.name, "bytes": p.stat().st_size, "sha256": digest(p)}
        assert get(p) == spec
    for seed, source_seed in zip(SPEC["fresh"]["worlds_or_seeds"], PAID["heads"]):
        kseed = str(seed)
        h, rec = {}, {}
        for key in "CD":
            head, info = fit(*features[key], selected[key], seed)
            saved = dump(base/f"{key}-{seed}.st", head, predictor="affine", outputs=10)
            h[key] = read(check(base/saved["file"], saved["sha256"]))[0]
            rec[key] = dict(**saved, **info)
        assert rec["C"]["subset_sha256"] == rec["D"]["subset_sha256"]
        indexes = subsample(features["C"][1], seed)
        tic = perf_counter()
        pooled = pooling(features, indexes, penalty)
        elapsed = perf_counter()-tic
        saved = dump(base/f"pooled-{seed}.st", pooled, predictor="affine", outputs=10)
        h["pooled"] = read(check(base/saved["file"], saved["sha256"]))[0]
        rec["pooled"] = dict(**saved, seed=seed, fit_s=elapsed, examples=2*len(indexes),
                             regularization=penalty)
        h["source"] = read(paid(PAID["heads"][source_seed]))[0]
        rec["source"] = PAID["heads"][source_seed]
        material[kseed], records[kseed] = h, rec
    return material, records, dispatch


def size(records, routing, mode):
    values = set()
    for rec in records.values():
        keys = "CD" if mode == "matched" else [mode]
        values.add(sum(rec[k]["bytes"] for k in keys) + routing[mode]["bytes"])
    assert len(values) == 1
    return values.pop()


def evaluate_heads(z, y, heads, key):
    return {mode: {seed: metrics(scores(z, h[key if mode == "matched" else mode]), y)
                   for seed, h in heads.items()} for mode in MODES}
