"""The delivered sampling grid, relative coarsening and patch width are distinct."""

import argparse
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from bundle import load, store
from contract import ALL, LOCK, LOG, OPEN, TRAIN, WORK, D, allowed, read, setup, write
from geography import index, path_for


def relabel(a):
    assert a.dtype.kind in "iu" and 0 <= a.min() <= a.max() < 20
    table = np.full(20, 4, dtype=np.int64)
    table[[0, 1, 3, 19]] = [0, 1, 3, -1]
    table[D["cereal"]] = 2
    return torch.from_numpy(table[a])


def middle(x, side):
    n = x.shape[-1]
    assert n == x.shape[-2] and n >= side and (n - side) % 2 == 0
    a = (n - side) // 2
    return x[..., a : a + side, a : a + side]


def observe(split, row, s):
    info = row["objects"][s]
    path = path_for(split, s, info)
    if s == "spot":
        import rasterio

        with rasterio.open(path) as ds:
            assert (ds.count, ds.height, ds.width) == (3, 1280, 1280)
            x = ds.read(window=((520, 760), (520, 760)))
            assert x.dtype == np.uint8
        return torch.tensor(x, dtype=torch.float32)
    a = np.load(path, mmap_mode="r", allow_pickle=False)
    n = D["sensors"][s]["channels"]
    assert a.shape == (info["frames"], n, 128, 128)
    x = middle(a, D["side"])[info["index"]]
    return torch.from_numpy(x.astype(np.float32))


def target(split, row):
    p = path_for(split, "target", row["objects"]["target"])
    x = np.load(p, allow_pickle=False)
    assert x.shape == (3, 128, 128)
    return relabel(middle(x[0], D["side"]))


def block(x, r):
    assert x.ndim in (4, 5) and r > 0 and x.shape[-1] % r == 0 and x.shape[-2] % r == 0
    if r == 1:
        return x
    small = F.avg_pool2d(x.reshape(-1, *x.shape[-3:]), kernel_size=r, stride=r)
    return F.interpolate(small, scale_factor=r, mode="nearest").reshape(x.shape)


def normalize(x, r):
    z = block(x, r)
    dims = (1, 3, 4) if x.ndim == 5 else (2, 3)
    std, mu = torch.std_mean(z, dim=dims, correction=0, keepdim=True)
    return (z - mu) / std.clamp_min(1e-6)


def make(split, dest=WORK):
    allowed(split)
    start = perf_counter()
    rows = index()["sites"][split]
    sensors = ALL if split == "test" else TRAIN
    ids = [r["patch"] for r in rows]
    areas = sorted({r["tile"] for r in rows})
    assert len(areas) == 2
    y = torch.stack([target(split, r) for r in rows])
    geo = torch.tensor([areas.index(r["tile"]) for r in rows])
    valid = y >= 0
    facts = {
        "ids": ids,
        "areas": areas,
        "counts": torch.bincount(geo).tolist(),
        "class_counts": torch.bincount(y[valid], minlength=5).tolist(),
        "void": int((~valid).sum()),
        "void_sites": int((~valid.flatten(1).any(1)).sum()),
        "classes_in_area": [
            torch.bincount(y[(geo == a)[:, None, None] & valid], minlength=5).tolist()
            for a in range(2)
        ],
    }
    records = {
        "targets": store(
            dest / (split + "-target.st"), {"y": y, "region": geo}, split=split, ids=ids
        )
    }
    for s in sensors:
        x = torch.stack([observe(split, r, s) for r in rows])
        assert torch.isfinite(x).all()
        values = {"x": x}
        if s != "spot":
            values["dates"] = torch.tensor([r["objects"][s]["days"] for r in rows])
        records[s] = store(dest / f"{split}-{s}.st", values, split=split, ids=ids, sensor=s)
    return {"facts": facts, "records": records, "wall_s": perf_counter() - start}


def inputs(split, s, dest=WORK):
    allowed(split, s)
    pack = read(LOG / ("DATA_" + split.upper() + ".json"))
    values, meta = load(pack["records"][s], dest)
    assert meta == {"split": split, "ids": pack["facts"]["ids"], "sensor": s}
    return values["x"], values.get("dates")


def truth(split, dest=WORK):
    allowed(split)
    pack = read(LOG / ("DATA_" + split.upper() + ".json"))
    data, meta = load(pack["records"]["targets"], dest)
    assert meta == {"split": split, "ids": pack["facts"]["ids"]}
    return data["y"], data["region"]


if __name__ == "__main__":
    setup()
    p = argparse.ArgumentParser()
    p.add_argument("split", choices=["train", "dev"])
    which = p.parse_args().split
    if LOCK.exists() or OPEN.exists():
        raise RuntimeError("frozen")
    result = make(which)
    write(LOG / ("DATA_" + which.upper() + ".json"), result)
    print(which, result["facts"]["class_counts"], result["facts"]["void_sites"], result["wall_s"])
