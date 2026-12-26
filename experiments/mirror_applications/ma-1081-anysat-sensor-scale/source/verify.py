"""Verify evidence with the original split and settings. All outcome files remain read-only."""

import argparse
import csv
import re
import subprocess
import sys
from collections import Counter
from time import perf_counter

import numpy as np
import torch
from audit import verify_inputs
from bundle import restore
from clockwork import calculations
from contract import (
    ALL,
    DEV,
    FILE,
    HOME,
    LOCK,
    LOG,
    OPEN,
    SEEDS,
    TAGS,
    VIEWS,
    WORK,
    digest,
    environment,
    read,
    setup,
    write,
)
from diagnostics import compare
from encode import cached, cells, code, process
from evaluation import as_csv, judge, metrics, score
from geography import catalog
from independent import counts_archive, intervals, replay, times
from reproduce import ensure_sealed_history
from sampling import inputs
from torch import nn


def unittests():
    run = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
        cwd=HOME,
        check=True,
        capture_output=True,
        text=True,
    )
    result = run.stdout + run.stderr
    assert result.strip().endswith("OK")
    n = int(re.search(r"Ran (\d+) tests", result).group(1))
    assert n >= 26
    print(n, "tests passed", flush=True)
    return {
        "command": "PYTHONPATH=source python -B -m unittest discover -s tests",
        "passed": n,
        "failed": 0,
    }


def provenance():
    ensure_sealed_history()
    verify_inputs()
    index = catalog()
    assert index == read(LOG / "INPUTS.json")
    count = {}
    for split, rows in index["sites"].items():
        count[split] = sum(len(r["objects"]) for r in rows)
        assert [r["patch"] for r in rows] == read(LOG / f"DATA_{split.upper()}.json")["facts"][
            "ids"
        ]
    assert count == {"train": 216, "dev": 60, "test": 256}
    doc = read(LOG / "FIT.json")
    curves = doc["development"]["native"]["dev"]
    epochs = doc["epochs"]
    assert doc["selection_seed"] == DEV and set(curves) == {"6", "12", "24"}
    assert epochs == int(max(curves, key=lambda x: curves[x]["mean"]))
    train_support = sum(read(LOG / "DATA_TRAIN.json")["facts"]["class_counts"])
    assert set(doc["final"]) == set(map(str, SEEDS))
    for seed, table in doc["final"].items():
        fits = table["training"]
        assert set(fits) == set(TAGS)
        assert set(table["artifacts"]) == set(VIEWS)
        assert len({item["order"] for item in fits.values()}) == 1
        for row in fits.values():
            assert row["steps"] == 12 * epochs and row["seed"] == int(seed)
            assert row["dev"] == {} and row["best_epoch"] is None
            assert row["valid_token_exposures"] == train_support * epochs * 4
            assert row["images"] == 72 * epochs * 4 and row["optimization_s"] > 0
    checks = {}
    for stage in ("development", "fit", "test"):
        trace = read(WORK / f"replay-{stage}.json")
        assert trace["stage"] == stage and trace["lock_sha256"] == digest(LOCK)
        assert trace["fit_sha256"] == digest(LOG / "FIT.json")
        assert trace["environment"] == environment()
        checks[stage] = trace["replayed"]
    assert checks["development"]["encoded"] == 368 and checks["development"]["input_arrays"] == 6
    assert checks["development"]["encoder"]["exact"] == 5
    assert checks["test"]["encoded"] == 768 and checks["test"]["input_arrays"] == 4
    assert checks["fit"] == {
        "development": 9,
        "fresh": 27,
        "paid_policy_files": 39,
        "exact_orders_losses_dev_scores_and_paid_hashes": True,
    }
    return {
        "replay": checks,
        "objects": count,
        "min_distances_m": index["min_distances_m"],
        "dev_selected": epochs,
        "matching_order_per_seed": True,
        "fitted_before_opening": True,
    }


def verify_mac(net, s, x, d):
    # Observe the actual invocation shapes of every dense and convolutional projection.
    totals = Counter()
    links = []

    def hook(name):
        def count(layer, args, out):
            if isinstance(layer, nn.Linear):
                totals[name] += out.numel() * layer.in_features
            elif isinstance(layer, nn.Conv2d):
                totals[name] += (
                    out.numel()
                    * int(np.prod(layer.kernel_size))
                    * layer.in_channels
                    // layer.groups
                )

        return count

    for name, layer in net.model.named_modules():
        if isinstance(layer, (nn.Linear, nn.Conv2d)):
            links.append(layer.register_forward_hook(hook(name.split(".")[0])))
    try:
        z = process(net, s, 4, x[:1], None if d is None else d[:1])
    finally:
        for h in links:
            h.remove()
    assert torch.isfinite(z).all()
    t = calculations(s, "view", 4)
    temporal = 0 if s == "spot" else 576 * 4 * (128 + 768)
    spatial = 2 * 768 * (6 * 36 * 17 * 17 + 7 * 37 * 37)
    assert totals["projector_" + s] + temporal == t["projection_mac"], (s, totals, t)
    assert sum(totals.values()) + temporal + spatial == t["encoder_mac"], (s, totals, t)
    return {
        "dense_conv_mac": dict(totals),
        "attention_mac": int(temporal + spatial),
        "encoder_mac": t["encoder_mac"],
    }


@torch.inference_mode()
def spots():
    net = restore(read(LOG / "BACKBONE.json")["reduced"])
    mac = {}
    tested = 0
    parity = 0
    for split in ["train", "dev", "test"]:
        sensor = None
        log = read(LOG / f"FEATURE_{split.upper()}.json")["features"]
        for s, r in cells(split):
            if sensor != s:
                x, d = inputs(split, s)
                if split == "test":
                    mac[s] = verify_mac(net, s, x, d)
                sensor = s
            f = cached(split, s, r)
            row = log[code(s, r)]
            assert row["parity_max"] == 0.0
            parity += row["parity_examples"]
            for window in [slice(0, 4), slice(-4, None)]:
                z = process(net, s, r, x[window], None if d is None else d[window])
                assert torch.equal(z, f[window])
                tested += len(z)
        print("encoder replay", split, flush=True)
    assert tested == 160 and parity == 40 and set(mac) == set(ALL)
    return {
        "exact_cached_examples": tested,
        "release_against_reduced": parity,
        "cells": 20,
        "max_error": 0.0,
        "observed_compute": mac,
    }


def resolve():
    cm, geo = counts_archive()
    trace = read(LOG / "TIMING.json")
    clocks = times(trace)
    p = HOME / "RESULTS_CORE.csv"
    with p.open() as f:
        table = list(csv.DictReader(f))
    result = replay(table, cm, geo)
    stats = read(LOG / "METRICS.json")
    contrasts = intervals(cm, geo, stats)
    assert metrics(cm, geo) == stats
    print("independent site metrics and intervals agree", flush=True)
    rows, original, areas = score(trace)
    assert np.array_equal(cm, original) and np.array_equal(areas, geo)
    assert p.read_text() == as_csv(rows)
    dec = judge(stats, read(LOG / "DATA_TEST.json")["facts"], rows)
    assert dec == read(LOG / "DECISION.json")
    return dec, result, contrasts, clocks


def run(record):
    started = perf_counter()
    src = provenance()
    tests = unittests()
    probe = spots()
    verdict, resampled, ci, clocks = resolve()
    parts = compare()
    paths = [
        LOCK,
        FILE,
        HOME / "DIAGNOSTICS.md",
        HOME / "DECOMPOSITION.csv",
        HOME / "ALGEBRA.csv",
        HOME / "RESULTS_CORE.csv",
        *sorted(LOG.glob("*.json")),
        LOG / "SITES.npz",
    ]
    report = {
        "experiment_id": "MA-1081",
        "verification_passed": True,
        "tests": tests,
        "serialization": {
            "roundtrip_checked": True,
            "byte_exact": True,
            "files": 40,
            "heads": 39,
            "deployed_encoder": 1,
            "other_recreated_exports": 4,
        },
        "metric_replay": resampled,
        "fresh_split_integrity_checked": True,
        "decision": verdict["decision"],
        "audit_opened": True,
        "unit_tests_passed": tests["passed"],
        "hashes": {str(k.relative_to(HOME)): digest(k) for k in paths},
        "code_revision": read(LOCK)["revision"],
        "freeze_revision": read(OPEN)["revision"],
        "checks": {
            "source": src,
            "decomposition": {k: v for k, v in parts.items() if k != "panels"},
            "encoder": probe,
            "intervals": ci,
            "clock": clocks,
            "full_csv_byte_exact": True,
            "environment": environment(),
        },
        "verification_wall_seconds": perf_counter() - started,
    }
    p = HOME / "VERIFICATION.json"
    if record:
        write(p, report)
    else:
        checked = read(p)
        for k, v in report.items():
            if k not in ("verification_wall_seconds", "checks"):
                assert checked[k] == v, (k, checked[k], v)
        for k in ["encoder", "clock", "full_csv_byte_exact", "intervals", "decomposition"]:
            assert checked["checks"][k] == report["checks"][k]
    print("verified", report["decision"], resampled, ci, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--record", action="store_true", help="write VERIFICATION.json instead of comparing with it"
    )
    args = parser.parse_args()
    setup()
    run(args.record)
