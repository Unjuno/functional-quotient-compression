"""Three regions. Time the actual spatial operation, no free residual caches."""

import itertools
from time import perf_counter, perf_counter_ns

import numpy as np
import torch
from bundle import restore
from contract import ALL, LOG, SEEDS, VIEWS, WORK, D, read, require_open, write
from encode import cached, process
from heads import ALT, LOCAL, restore_head
from sampling import inputs


def calculations(sensor, tag, r):
    # Principal linear/conv, matmul MACs. Omit RPE, nonlinear, normalization and indexing overhead.
    c = D["sensors"][sensor]["channels"]
    n = 24 * 24
    d = 768
    if sensor == "spot":
        proj = n * (10 * 10 * c * d + 2 * 1536 * d)
    else:
        dims = [c, 96, 384, 768, 1536, 768]
        first = sum(a * b for a, b in itertools.pairwise(dims))
        proj = n * (4 * (first + d * 128 + 128 + d) + d * d)
    # 36 spatial sequences of 16 observations + 1 CLS. One sequence of 36 + CLS.
    spatial = 6 * 36 * (17 * 12 * d * d + 2 * 17 * 17 * d)
    patch = 6 * (37 * 12 * d * d + 2 * 37 * 37 * d)
    combination = (
        37 * 11 * d * d + 2 * 37 * 37 * d
    )  # external learned queries, without a q projection
    enc = proj + spatial + patch + combination
    model = ALT.get(tag, tag)
    dense = n * 1536 * 5
    if model == "rank1":
        dense += n * (1536 + 5)
    if tag == "interpolate" or model == "free":
        dense += n * 1536 * 5
    # Average includes 8 additions and an output scale, then subtraction of the mean.
    local = 10 * 1536 * n if model in LOCAL else 0
    if model in {"view", "scalar", "spatial", "common", "gate"}:
        local += n * 1536 * 2 + (1 if model == "scalar" else 1536)
    if model == "free":
        local += 2 * n * 5
    if tag == "interpolate":
        local += 3 * n * 5
    # Count mean-pool arithmetic for the delivered sampling block before repeat.
    side = int(240 / D["sensors"][sensor]["nominal_m"])
    sample = (side * side * c * (1 if sensor == "spot" else 4)) if r > 1 else 0
    return {
        "encoder_mac": enc,
        "projection_mac": proj,
        "decoder_mac": dense,
        "total_mac": enc + dense,
        "local_ops": local,
        "sampling_ops": sample,
    }


def bench(names, f, warm, n):
    traces = {k: [] for k in names}
    for j in range(-warm, n):
        for i in range(len(names)):
            k = names[(j + i) % len(names)]
            start = perf_counter_ns()
            result = f(k)
            elapsed = perf_counter_ns() - start
            del result
            if j >= 0:
                traces[k].append(elapsed)
    return {
        k: {
            "ns": v,
            "ms": float(np.median(v) * 1.0e-6),
            "p95": float(np.quantile(v, 0.95) * 1.0e-6),
            "images_s": float(4.0e9 / np.median(v)),
        }
        for k, v in traces.items()
    }


@torch.inference_mode()
def benchmark(resume=False):
    require_open()
    start = perf_counter()
    net = restore(read(LOG / "BACKBONE.json")["reduced"])
    records = read(LOG / "FIT.json")["final"][str(SEEDS[0])]["artifacts"]
    heads = {k: restore_head(v)[0] for k, v in records.items()}
    rng = np.random.default_rng(1081040)
    result = {}
    for s in ALL:
        order = rng.permutation(VIEWS).tolist()
        path = WORK / f"bench-{s}.json"
        if resume and path.is_file():
            data = read(path)
            assert data["order"] == order and data["frozen"] == read(LOG / "OPENED.json")
            result[s] = data
            continue
        x, days = inputs("test", s)
        x = x[:4]
        if days is not None:
            days = days[:4]

        def classify(z, k, s=s, r=4):
            return heads[k](z, s, r, k).argmax(-1)

        def run(k, x=x, days=days, s=s, fn=classify):
            z = process(net, s, 4, x, days)
            if k == "encoder":
                return z
            return fn(z, k)

        head = {}
        for r in [2, 4]:
            z = cached("test", s, r)[:4]
            f = lambda k, z=z, r=r, fn=classify: fn(z, k, r=r)
            head[str(r)] = bench(order, f, 5, 61)
            if r == 4:
                assert torch.equal(z, run("encoder"))
                assert torch.equal(f("view"), run("view"))
        print("timing heads", s, flush=True)
        full = bench(["encoder", *order], run, 3, 9)
        result[s] = {
            "order": order,
            "full": full,
            "head": head,
            "frozen": read(LOG / "OPENED.json"),
        }
        write(path, result[s])
        print("timing full", s, "done", flush=True)
    return {
        "sensors": result,
        "seed": SEEDS[0],
        "batch": 4,
        "seconds_this_call": perf_counter() - start,
    }
