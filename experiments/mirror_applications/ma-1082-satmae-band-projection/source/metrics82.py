"""Fixed prediction-level estimands and whole spatial-cell bootstrap."""

import numpy as np
import torch
from develop import score
from shared82 import TAGS

SIMPLE = ["tie", "wavelength", "diagonal", "free"]
SEEDS = ["0", "108211", "108212", "108213"]


def bootstrap(y, p, cells):
    ids, idx = np.unique(cells, return_inverse=True)
    n = len(ids)
    weights = np.random.default_rng(108220).multinomial(n, np.full(n, 1 / n), 2000)
    dist = {}
    bycell = {}
    for tag, v in p.items():
        cm = np.bincount(idx * 100 + y * 10 + v, minlength=n * 100).reshape(n, 100)
        counts = (weights @ cm).reshape(-1, 10, 10)
        dist[tag] = (
            2
            * counts.diagonal(axis1=1, axis2=2)
            / (counts.sum(1) + counts.sum(2)).clip(min=1)
        ).mean(1)
        bycell[tag] = dict(
            zip(ids.tolist(), np.bincount(idx, weights=(v == y)).astype(int).tolist())
        )
    return {
        k: np.quantile(dist["view"] - dist[k], [0.025, 0.975]).tolist()
        for k in p
        if k != "view"
    }, bycell


def judge(rows, intervals, facts):
    by = {(r["method"], r["seed"]): r for r in rows}
    assert len(rows) == len(by) == len(TAGS) * len(SEEDS)
    main = {k: by[k, "0"] for k in TAGS}
    v = main["view"]
    n = main["native"]
    delta = {k: v["macro_f1"] - r["macro_f1"] for k, r in main.items()}
    support = {
        "sites": facts["n"] >= 180,
        "classes": sum(i > 0 for i in facts["per_class"].values()) >= 8,
        "cells": facts["spatial_cells"] >= 15,
        "quality": n["macro_f1"] >= 0.45,
    }
    storage = {
        "patch": v["patch_bytes"] <= 0.65 * n["patch_bytes"],
        "diagonal": v["patch_bytes"] <= 1.05 * main["diagonal"]["patch_bytes"],
        "total": v["total_bytes"] < n["total_bytes"],
    }
    points = {k: delta[k] >= 0.005 for k in SIMPLE + ["reverse"]}
    points.update(native=delta["native"] >= -0.015, lowrank=delta["lowrank"] >= -0.01)
    extra = {
        "intervals": all(intervals[k][0] > 0 for k in SIMPLE),
        "runtime": v["full_ms"] <= 1.15 * n["full_ms"],
        "subsamples": all(
            by["view", s]["macro_f1"] - by["native", s]["macro_f1"] >= -0.02
            for s in SEEDS[1:]
        ),
    }
    decision = (
        "NOT ESTABLISHED"
        if not all(support.values())
        else "FAIL"
        if not all([*storage.values(), *points.values()])
        else "PASS"
        if all(extra.values())
        else "PROMISING"
    )
    return {
        "decision": decision,
        "delta": delta,
        "support": support,
        "storage": storage,
        "points": points,
        "extra": extra,
    }


def summarize(pred, doc, times, site):
    y = np.array(site["y"])
    rows = []
    for tag in TAGS:
        c = doc["common"]["bytes"]
        p = doc["patches"][tag]["bytes"]
        for seed in SEEDS:
            h = doc["records"][tag]["heads"][seed]
            a = score(torch.tensor(y), torch.tensor(pred[tag][seed]))
            a.pop("confusion")
            f = a.pop("f1")
            macs = 144 * 10 * 64 * 768
            op = 0
            if tag in ["view", "reverse"]:
                macs += 96**2 * 16
            if tag == "free":
                macs += 96**2 * 32
            if tag in ["wavelength", "diagonal"]:
                op = 96**2 * 8
            if tag == "wavelength":
                macs += 16
            if tag == "lowrank":
                macs += 2 * 144 * (256 + 768)
            transformer = 12 * (12 * 433 * 768**2 + 2 * 433**2 * 768)
            rows.append(
                dict(
                    experiment_id="MA-1082",
                    method=tag,
                    seed=seed,
                    **a,
                    **{f"f1_{j}": v for j, v in enumerate(f)},
                    common_bytes=c,
                    patch_bytes=p,
                    probe_bytes=h["file"]["bytes"],
                    total_bytes=c + p + h["file"]["bytes"],
                    train_examples=h["examples"],
                    updates=0,
                    held_examples=len(y),
                    macs=transformer + macs + 7680,
                    patch_macs=macs,
                    scale_ops=op,
                    **{
                        key + "_" + t: v[t]
                        for key, w in times.items()
                        for v in [w[tag]]
                        for t in ["ms", "p95", "images_s"]
                    },
                )
            )
    ci, bycell = bootstrap(
        y, {k: np.array(v["0"]) for k, v in pred.items()}, site["cells"]
    )
    return rows, {
        "intervals": ci,
        "correct_by_cell": bycell,
        "decision": judge(rows, ci, site["facts"]),
    }
