"""Independent timing repeat on the same paid CPU models and feature batches."""
import argparse
import json
import os
import time
from collections import defaultdict

import numpy as np
import torch

from pack import THIS, TARGET, Server
from bench import RUN
from panels import CACHE, PANELS, dataset, frozen, sha, init, environment, save
from pack_report import csv_text

PLAN = THIS / "TIMING_CHECK.json"
SPEC = json.loads(PLAN.read_text())
METHODS, FORMATS = SPEC["methods"], SPEC["modes"]
RAW = THIS / "runs/stability.json"
TABLE = THIS / "runs/stability.csv"
PASSES = THIS / "runs/speed_counts.csv"
KEYS = [(k, m) for k in METHODS for m in FORMATS]


@torch.inference_mode()
def measure():
    assert not RAW.exists()
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    init()
    rng = np.random.default_rng(107396)
    f = frozen()
    doc = json.loads(RUN.read_text())
    src = {(r["panel"], r["seed"], r["method"], r["mode"]): r for r in doc["records"]}
    results = []
    start = time.perf_counter()
    for w in PANELS:
        p = w["name"]
        _, sample, _ = dataset(w, "audit")
        for seed in f["seeds"]:
            directory = f"{p}_{seed}"
            batch = sample.x[(torch.arange(512) + seed * 127) % len(sample)]
            models = {}
            recorded = {k: [] for k in KEYS}
            for name, mode in KEYS:
                path = TARGET / directory / (name + "." + mode + ".bin")
                r = src[p, seed, name, mode]
                assert sha(path) == r["sha256"]
                paid = CACHE / "reconstructed" / directory / (name + ".bin")
                assert sha(paid) == r["source_sha256"]
                model = Server(path.read_bytes(), paid.read_bytes())
                models[name, mode] = model
                assert torch.equal(model(batch), models[name, "native"](batch))
                for _ in range(32):
                    model(batch)
            orders = []
            for rep in range(12):
                indices = rng.permutation(len(KEYS)).tolist()
                orders.append(indices)
                for i in indices + indices[::-1]:
                    model = models[KEYS[i]]
                    t0 = time.perf_counter_ns()
                    for _ in range(32):
                        model(batch)
                    elapsed = time.perf_counter_ns() - t0
                    recorded[KEYS[i]].append(elapsed)
            results.append(dict(panel=p, seed=seed, orders=orders, times=[recorded[k] for k in KEYS]))
            print(p, seed, time.perf_counter() - start, flush=True)
    save(RAW, dict(protocol_sha256=sha(PLAN), original_sha256=sha(RUN), source_sha256=sha(
        THIS / "source/stability.py"), methods=KEYS, blocks=results, processor=cpu, environment=environment(),
        wall_s=time.perf_counter() - start))


def tables():
    f = frozen()
    raw = json.loads(RAW.read_text())
    assert raw["source_sha256"] == sha(THIS / "source/stability.py")
    assert raw["protocol_sha256"] == sha(PLAN) and raw["original_sha256"] == sha(RUN)
    assert [tuple(x) for x in raw["methods"]] == KEYS
    assert [(b["panel"], b["seed"]) for b in raw["blocks"]] == [
        (w["name"], s) for w in PANELS for s in f["seeds"]]
    rows, totals = [], defaultdict(list)
    rng = np.random.default_rng(107396)
    for b in raw["blocks"]:
        assert b["orders"] == [rng.permutation(len(KEYS)).tolist() for _ in range(12)]
        times = np.array(b["times"], dtype=np.int64)
        assert times.shape == (len(KEYS), 24) and (times > 0).all()
        rate = 512 * 64 * 1e9 / times.reshape(len(KEYS), 12, 2).sum(axis=2)
        q = dict(zip(KEYS, rate))
        for k, m in KEYS:
            ratios = q[k, m] / q["qr_add", m]
            rel = q[k, m] / q[k, "native"]
            rotate = q[k, m] / q["alias.matched.rotate", m]
            p10, p50, p90 = np.quantile(q[k, m], [.10, .50, .90])
            rows.append(dict(panel=b["panel"], seed=b["seed"], method=k, mode=m, qps_p10=p10,
                             qps_p50=p50, qps_p90=p90, median_vs_qr_add=np.median(ratios),
                             min_vs_qr_add=np.min(ratios), max_vs_qr_add=np.max(ratios),
                             median_vs_native=np.median(rel), median_vs_selected=np.median(rotate),
                             rounds_at_least_80pct=int((ratios >= .80).sum())))
            totals[k, m].append(rows[-1])
    counts = []
    for (k, m), g in totals.items():
        assert len(g) == 6
        ratios = [r["median_vs_qr_add"] for r in g]
        counts.append(dict(method=k, mode=m, blocks_at_least_80pct=sum(v >= .8 for v in ratios),
                           min_paired_median=min(ratios), max_paired_median=max(ratios),
                           min_vs_native=min(r["median_vs_native"] for r in g),
                           max_vs_native=max(r["median_vs_native"] for r in g)))
    return {TABLE: csv_text(rows), PASSES: csv_text(counts)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--measure", action="store_true")
    args = parser.parse_args()
    if args.measure:
        measure()
    for path, txt in tables().items():
        if args.measure:
            path.write_bytes(txt.encode())
        else:
            assert path.read_bytes() == txt.encode()
        print(path.name, len(txt))
