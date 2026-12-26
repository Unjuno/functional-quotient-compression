"""MAC accounting and interleaved timings for one-date encodings, including both direct paths."""

from time import perf_counter

import numpy as np
import torch
from clockwork import bench, calculations
from contract import read, write
from events import inputs
from frozen import ALL, ALT, LOG, OPEN, SEEDS, SENSORS, WORK, allowed
from readout import GAIN, LOCAL, restore_policy
from representation import features, process, restore


def proxy(s, policy, r):
    # Same encoder core as the parent with one frame per sensor instead of four.
    old = calculations(s, "native", r)
    n = 24 * 24
    temporal_end = 768 * 768 * n
    frame_cost = old["projection_mac"] - temporal_end
    assert frame_cost % 4 == 0
    proj = frame_cost // 4 + temporal_end
    encoder = old["encoder_mac"] - old["projection_mac"] + proj
    kind = "direct" if policy == "folded" else ALT.get(policy, policy)
    output = n * 1536
    head = output * (
        1
        + int(kind in ["direct", "linear"] or policy == "interpolate")
        + 2 * int(kind == "independent")
    )
    local = 10 * output * int(kind in LOCAL)
    if kind in GAIN:
        local += 2 * output + (1 if kind == "scalar" else 1536)
    if kind in ["direct", "linear"]:
        local += 2 * n
    if policy == "interpolate":
        local += 3 * n
    if kind == "independent":
        local += 4 * n
    return {
        "encoder_mac": encoder,
        "projection_mac": proj,
        "head_mac": head,
        "total_mac": encoder + head,
        "local_ops": local,
        "sampling_ops": (3 if s == "s1" else 10) * n * int(r > 1),
    }


@torch.inference_mode()
def benchmark(resume=False):
    allowed("test")
    start = perf_counter()
    net, cal = restore(read(LOG / "PREPARE.json")["encoder"])
    data = inputs("test", read(LOG / "TEST.json")["media"]["test"])
    paid = read(LOG / "FIT.json")["final"][str(SEEDS[0])]["policies"]
    heads = {k: restore_policy(row)[0] for k, row in paid.items()}
    rs = np.random.default_rng(1081140)
    records = {}
    for s in SENSORS:
        order = rs.permutation(ALL).tolist()
        progress = WORK / ("timed-" + s + ".json")
        if resume and progress.is_file():
            item = read(progress)
            assert item["order"] == order and item["open"] == read(OPEN)
            records[s] = item
            continue
        x = features("test", s, 4)[:4]

        def on_head(tag, s=s, x=x):
            return heads[tag](x, s, 4, tag) >= 0

        def run(tag, s=s):
            z = process(net, cal, s, 4, data, slice(0, 4))
            return z if tag == "encoder" else heads[tag](z, s, 4, tag) >= 0

        assert torch.equal(run("encoder"), x)
        assert torch.equal(on_head("view"), run("view"))
        measured = bench(order, on_head, 5, 51)
        print("timed heads", s, flush=True)
        pipeline = bench(["encoder", *order], run, 2, 7)
        records[s] = {"order": order, "open": read(OPEN), "full": pipeline, "head": measured}
        write(progress, records[s])
        print("timed full", s, flush=True)
    return {
        "sensors": records,
        "seed": SEEDS[0],
        "batch": 4,
        "wall_this_call": perf_counter() - start,
    }


def times(c, s, r, k):
    return {
        kind + "_" + stat: (c["sensors"][s][kind][k][stat] if r == 4 else "")
        for kind in ["full", "head"]
        for stat in ["ms", "p95", "images_s"]
    }
