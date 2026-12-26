"""Three independent timing regions, each measured after warmup."""

import numpy as np
import torch
from study import NAMES, SENSORS, SEEDS, WORK, check, read
from physical import models, panel, stem_id, feature_id
from features80 import loaded
from scenes import normalize
from decoders import predict
from spectral import encode
from clock80 import mac, bench


def head(dev, tag, seed, dest=WORK):
    row = dev["heads"][tag][str(seed)]
    return read(check(dest / row["file"], row["sha256"]))


def cost(tag, sensor):
    info = mac(stem_id(tag, sensor))
    single = 64 * 768 * 7
    if tag == "mean":
        info["image_mac_with_fixed_kernel"] += single
        info["batch4_mac"] += single * 4
    info["head_mac_per_image"] = single * (2 if tag == "mean" else 1)
    return info


@torch.inference_mode()
def clocks(dev, held):
    net, stats, gs = models(dev["trunk"])
    data = normalize(panel("audit", "test")[0], stats, "test")
    first = SEEDS[0]
    heads = {tag: head(dev, tag, first) for tag in NAMES}
    out = {}
    for sensor in SENSORS:
        samples = data[sensor][:4]
        cache = {k: loaded(WORK, v)["x"] for k, v in held["features"][sensor].items()}
        order = np.random.default_rng(108124 + int(sensor == "S")).permutation(NAMES).tolist()

        def generate(tag, sensor=sensor):
            return gs[stem_id(tag, sensor)](sensor, "test")

        def classify(tag, sensor=sensor, cache=cache):
            x = cache[feature_id(tag, sensor)]
            return predict(x, heads[tag], sensor, "test")

        def full(tag, sensor=sensor, samples=samples, generate=generate):
            return predict(encode(net, samples, generate(tag)), heads[tag], sensor, "test")

        results = dict(
            order=order,
            gen=bench(generate, order, 3, 15),
            head=bench(classify, order, 3, 31),
            batch=bench(full, order, 3, 9),
            mac={k: cost(k, sensor) for k in NAMES},
            seed=first,
        )
        for k in NAMES:
            results["batch"][k]["ips"] = 4000.0 / results["batch"][k]["median_ms"]
        out[sensor] = results
        print("timing", sensor, flush=True)
    return out
