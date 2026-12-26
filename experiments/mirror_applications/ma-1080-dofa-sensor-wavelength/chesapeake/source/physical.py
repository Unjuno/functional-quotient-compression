"""Read only allowed TIFF pages, preserve paid DOFA stems, and compute distinct features once."""

from contextlib import ExitStack
from hashlib import sha256
import tarfile
from time import perf_counter

import numpy as np
import torch
from study import (
    RAW,
    D,
    DEST,
    WORK,
    SENSORS,
    NAMES,
    MODELS,
    check,
    read,
    dump,
    write,
    setup,
    FREEZE,
    OPEN,
    split,
    require_audit,
    compact,
)
from scenes import read_page, target, normalize
from spectral import generators, load_trunk, tokens
from features80 import compute, rel

# Mapping is part of every classifier's paid metadata. Reversal is an intervention on the same angles.
POLICY = dict(
    shared="native",
    half_mix="native",
    half_flip="native",
    private="native",
    by_role="native",
    mean="native",
    offset="native_sensor",
    compiled="compiled",
    rank8="rank8",
    gate="gate",
    free="free",
    rotate="mirror",
    constant_S="constant",
    inverse_fixed="reverse",
    constant_fixed="constant",
    zero_fixed="rank8",
)
assert list(POLICY) == NAMES


def stem_id(tag, sensor):
    k = POLICY[tag]
    return ("reverse" if sensor == "L" else "mirror") if k == "constant" else k


def physical(tag):
    return "mirror" if POLICY[tag] in ["constant", "reverse"] else POLICY[tag]


def feature_id(tag, sensor):
    sid = stem_id(tag, sensor)
    return "native" if sid == "compiled" else sid


def distinct(sensor, split_name):
    order = ["native", "native_sensor", "rank8", "gate", "free", "mirror"]
    if split_name == "audit" or sensor == "L":
        order.append("reverse")
    return order


def panel(which, context):
    if which == "audit":
        require_audit()
    elif which != "train" or context != "fit":
        raise ValueError("unused scenes and held train spectra stay closed")
    selection = split()[which]
    groups = sorted({s for _, s, _ in selection})
    counts, raw = [], {k: [] for k in SENSORS}
    with ExitStack() as stack:
        files = {
            k: stack.enter_context(tarfile.open(check(RAW / k, h), mode="r:"))
            for k, h in D["hashes"].items()
            if k.endswith(".tar")
        }
        for tile, scene, shard in selection:
            tar = files[shard]
            for k, suffix in [("L", "landsat"), ("S", "s2")]:
                raw[k].append(read_page(tar, tile, suffix, SENSORS[k][context]))
            counts.append(target(read_page(tar, tile, "label", None)))
    x = {k: torch.from_numpy(np.stack(v)) / 10000 for k, v in raw.items()}
    y = torch.from_numpy(np.stack(counts))
    ix = torch.tensor([groups.index(scene) for _, scene, _ in selection])
    assert all(t.shape == (len(y), 3, 128, 128) and torch.isfinite(t).all() for t in x.values())
    facts = dict(
        split=which,
        context=context,
        scenes=groups,
        tiles=len(y),
        membership=sha256(compact(selection).encode()).hexdigest(),
        per_scene=ix.bincount().tolist(),
        valid_per_scene=[int(y[ix == i].sum()) for i in range(len(groups))],
        valid_pixels=int(y.sum()),
        class_support=y.sum((0, 1)).tolist(),
        mask_sha256=sha256(y.numpy().tobytes()).hexdigest(),
        input_sha256={k: sha256(t.numpy().tobytes()).hexdigest() for k, t in x.items()},
    )
    return x, y, ix, facts


def make_trunk(dest):
    r = MODELS["trunk"]
    state, meta = read(check(DEST / r["file"], r["sha256"]))
    meta["labels"] = D["classes"]
    return dump(dest / "chesapeake.st", state, **meta)


def models(trunk, dest=WORK):
    net, stats, meta = load_trunk(check(dest / trunk["file"], trunk["sha256"]))
    assert meta["labels"] == D["classes"] and meta["sensors"] == SENSORS
    gs = generators(MODELS, DEST)
    return net, stats, gs


@torch.inference_mode()
def extract(trunk, which, ctx, dest=WORK):
    start = perf_counter()
    raw, y, ix, facts = panel(which, ctx)
    net, stats, gs = models(trunk, dest)
    data = normalize(raw, stats, ctx)
    label = f"{which}-{ctx}"
    outputs = {}
    truth = dump(dest / (label + "-truth.st"), dict(y=y, scene=ix), scenes=facts["scenes"])
    for sensor, x in data.items():
        sub = outputs[sensor] = {}
        base = gs["native"](sensor, ctx)
        if ctx == "test":
            assert all(torch.equal(a, b) for a, b in zip(gs["compiled"](sensor, ctx), base))
        ref = tokens(x, *base)
        for sid in distinct(sensor, which):
            t0 = perf_counter()
            kernel = gs[sid](sensor, ctx)
            feat = compute(net, x, kernel)
            seconds = perf_counter() - t0
            if sid == "native":
                original = feat
            assert feat.shape == (len(y), 64, 768) and torch.isfinite(feat).all()
            row = dump(
                dest / f"{label}-{sensor}-{sid}.st", dict(x=feat), sensor=sensor, method=sid, ctx=ctx
            )
            sub[sid] = dict(
                **row,
                seconds=seconds,
                patch_rel=rel(tokens(x, *kernel), ref),
                feature_rel=rel(feat, original),
            )
            print(label, sensor, sid, f"{seconds:.2f}s", flush=True)
    return dict(features=outputs, truth=truth, facts=facts, wall_s=perf_counter() - start)


def prepare():
    if FREEZE.exists() or OPEN.exists():
        raise RuntimeError("preparation closed")
    trunk = make_trunk(WORK)
    ev = extract(trunk, "train", "fit")
    write(WORK / "training.json", dict(trunk=trunk, training=ev, opened=False))


if __name__ == "__main__":
    setup()
    prepare()
