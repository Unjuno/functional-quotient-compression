"""Warm resident CPU timings in a cyclic order. Disk and raster IO are excluded."""

from time import perf_counter_ns
import numpy as np
import torch

from settings import NAMES, SENSORS, P, check
from features80 import loaded
from readout import logits
from scenes import normalize, panel
from spectral import encode, generators, load_trunk, D, S, H


def mac(tag, n=3):
    length = 129 + n
    context = n * 2 * H**2 + length * (4 * H**2 + 2 * 2048 * H) + 2 * length**2 * H + H * D
    f = S * D
    if tag == "compiled":
        stem = 0
    elif tag in ["native", "independent", "native_sensor"]:
        stem = context + n * H * f
    else:
        stem = context + n * (H * 8 + 8 * f + H * D)
        stem += n * f * ({"gate": 1, "stationary": 2, "mirror": 2, "reverse": 2, "free": 2}.get(tag, 0))
    seq = 65
    trunk = 64 * f * n + 12 * (12 * seq * D * D + 2 * seq * seq * D) + 64 * D * 7
    return dict(
        generator_mac=stem,
        image_mac_with_fixed_kernel=trunk,
        batch4_mac=stem + 4 * trunk,
        kernel_bytes=(n * f + D) * 4,
    )


def bench(clock, order, warm, runs):
    samples = {k: [] for k in order}
    for step in range(-warm, runs):
        for i in range(len(order)):
            k = order[(i + step) % len(order)]
            t0 = perf_counter_ns()
            result = clock(k)
            elapsed = perf_counter_ns() - t0
            del result
            if step >= 0:
                samples[k].append(elapsed)
    stats = {}
    for k, t in samples.items():
        stats[k] = dict(
            median_ms=float(np.median(t) * 1e-6),
            p95_ms=float(np.quantile(t, 0.95) * 1e-6),
            nanoseconds=t,
        )
    return stats


@torch.inference_mode()
def benchmark(dev, dest):
    payload = dev["models"]
    trunk, stats, _ = load_trunk(check(dest / "trunk.st", payload["trunk"]["sha256"]))
    gs = generators(payload, dest)
    seed = str(P["fresh"]["worlds_or_seeds"][0])
    heads = {k: loaded(dest, h[seed]) for k, h in dev["heads"].items()}
    raw = panel("audit", "test")[0]
    x = normalize(raw, stats, "test")
    out = {}
    for sensor in SENSORS:
        images = x[sensor][:4]
        order = np.random.default_rng(108030 + int(sensor == "S")).permutation(NAMES).tolist()

        def run_stem(k, sensor=sensor):
            return gs[k](sensor, "test")

        def run_all(k, sensor=sensor, images=images, run_stem=run_stem):
            return logits(encode(trunk, images, run_stem(k)), heads[k], sensor)

        gen = bench(run_stem, order, 3, 21)
        batch = bench(run_all, order, 3, 9)
        out[sensor] = {"order": order, "gen": gen, "batch4": batch}
        for k in NAMES:
            batch[k]["images_s"] = 4000.0 / batch[k]["median_ms"]
        print("timed", sensor, flush=True)
    return dict(clock=out, macs={k: mac(k) for k in NAMES}, seed=seed)
