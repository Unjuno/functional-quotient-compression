"""Recreate the released encoder with the two necessary projectors. Pay calibration tensors."""

from time import perf_counter

import torch
from bundle import forward, load, parity, released, store
from contract import environment, read, upstream, write
from events import assemble, gap, inputs
from frozen import LOG, SENSORS, WORK, P, allowed, cells, developing, init
from sampling import block


def definition():
    return {
        "format": "AnySat_base",
        "source": P["upstream"]["commit"],
        "modalities": SENSORS,
        "patch_m": 40,
        "output": "dense",
        "grid_m": 10,
        "side": 24,
        "channels": 1536,
        "flash_attn": False,
        "dimensions": {"s1": 3, "s2": 10},
        "day": "ordinal within year / one observation per request",
        "class_names": ["land", "water"],
        "invalid": -1,
        "decision": "logit>=0",
        "features": {
            "s1": "VV,VH in dB, nan_to_num, VV/(VH+1e-10) clipped to +/- 1e4",
            "s2_indices_zero_based": [1, 2, 3, 4, 5, 6, 7, 8, 11, 12],
        },
        "preprocessing": "central 24x24, FP32 block area mean then repeat on original grid, standardize with supplied per-sensor means and deviations",
        "ratios": [1, 2, 3, 4],
        "dtype": "float32",
    }


def moments(train):
    result = {}
    for s in SENSORS:
        x = train[s]
        sd, m = torch.std_mean(x, dim=(0, 1, 3, 4), correction=0, keepdim=True)
        assert torch.isfinite(sd).all() and (sd > 0).all()
        result[s + "_mean"] = m
        result[s + "_std"] = sd.clamp_min(1e-6)
    return result


def save_encoder(full, stats, dest=WORK):
    keep = {
        k: v
        for k, v in full.model.state_dict().items()
        if not k.startswith("projector_") or k.split(".")[0][10:] in SENSORS
    }
    assert {k.split(".")[0] for k in keep if k.startswith("projector_")} == {
        "projector_s1",
        "projector_s2",
    }
    return store(
        dest / "flood.st",
        {**keep, **{"calibration." + k: v for k, v in stats.items()}},
        **definition(),
    )


def restore(rec, folder=WORK):
    upstream()
    from hubconf import AnySat

    args = {"modalities.all": SENSORS, "spatial_encoder.modalities.all": SENSORS}
    net = AnySat(model_size="base", flash_attn=False, **args).eval()
    state, meta = load(rec, folder)
    assert meta == definition()
    calib = {k.split(".")[1]: state.pop(k) for k in list(state) if k.startswith("calibration.")}
    assert set(calib) == {"s1_mean", "s1_std", "s2_mean", "s2_std"}
    net.model.load_state_dict(state, strict=True)
    return net, calib


def norm(x, stats, s, r):
    return (block(x, r) - stats[s + "_mean"]) / stats[s + "_std"]


def process(model, stats, s, r, data, idx):
    return forward(model, s, norm(data[s][idx], stats, s, r), data[s + "_dates"][idx])


def key(s, r):
    return s + "-" + str(r)


@torch.inference_mode()
def extract(net, full, stats, split, data, dest=WORK):
    res = {}
    for s, r in cells(split):
        allowed(split, r, s)
        n = len(data[s])
        err = parity(full, net, s, norm(data[s][:2], stats, s, r), data[s + "_dates"][:2])
        t = perf_counter()
        z = torch.cat([process(net, stats, s, r, data, slice(j, j + 4)) for j in range(0, n, 4)])
        elapsed = perf_counter() - t
        assert z.shape == (n, 24, 24, 1536) and torch.isfinite(z).all()
        rec = store(dest / f"{split}-{key(s, r)}.st", {"z": z}, split=split, sensor=s, ratio=r)
        res[key(s, r)] = {"features": rec, "images": n, "parity_max": err, "seconds": elapsed}
        print(split, key(s, r), round(elapsed, 1), err, flush=True)
    return res


def features(split, s, r, folder=WORK):
    allowed(split, r, s)
    doc = read(LOG / ("TEST.json" if split == "test" else "PREPARE.json"))
    rec = doc["features"][split][key(s, r)]["features"]
    raw, meta = load(rec, folder)
    assert meta == {"split": split, "sensor": s, "ratio": r}
    return raw["z"]


@torch.inference_mode()
def prepare(dest=WORK):
    start = perf_counter()
    media = {s: assemble(s, dest) for s in ["train", "dev"]}
    arrays = {s: inputs(s, part, dest) for s, part in media.items()}
    stats = moments(arrays["train"])
    full = released()
    enc = save_encoder(full, stats, dest)
    net, cal = restore(enc, dest)
    assert all(torch.equal(stats[k], cal[k]) for k in stats)
    z = {s: extract(net, full, cal, s, x, dest) for s, x in arrays.items()}
    return {
        "media": media,
        "features": z,
        "encoder": enc,
        "normalization": {k: v.flatten().tolist() for k, v in stats.items()},
        "environment": environment(),
        "wall_s": perf_counter() - start,
    }


@torch.inference_mode()
def test_inputs(dest=WORK, cache=WORK):
    allowed("test")
    t = perf_counter()
    ready = read(LOG / "PREPARE.json")
    media = assemble("test", dest)
    dist = gap(ready["media"], media)
    arrays = inputs("test", media, dest)
    net, cal = restore(ready["encoder"], cache)
    feats = extract(net, released(), cal, "test", arrays, dest)
    return {
        "media": {"test": media},
        "gap_km": dist,
        "features": {"test": feats},
        "wall_s": perf_counter() - t,
    }


if __name__ == "__main__":
    init()
    developing()
    p = LOG / "PREPARE.json"
    assert not p.is_file()
    doc = prepare()
    print(doc["encoder"], flush=True)
    write(p, doc)
