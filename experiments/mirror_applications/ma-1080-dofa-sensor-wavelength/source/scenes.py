"""Scene disjoint splits. TIFF has one page per role, so closed bands stay undecoded."""

import csv
from hashlib import sha256
from io import BytesIO
import tarfile

import numpy as np
import tifffile
import torch

from settings import INDEX, R, SENSORS, TAR, check, compact, require_audit


def partition():
    with check(INDEX, R["index_sha256"]).open() as handle:
        rows = list(csv.DictReader(handle))
    assert len({r["tile"] for r in rows}) == len(rows) == 362
    assert {r["task"] for r in rows} == {"urban_lc"}
    scenes = sorted({r["scene"] for r in rows}, key=lambda s: sha256(("MA1080:" + s).encode()).digest())
    assert len(scenes) == 29
    parts = {}
    for name, group in [("train", scenes[:16]), ("dev", scenes[16:20]), ("audit", scenes[20:])]:
        parts[name] = sorted((r["tile"], r["scene"]) for r in rows if r["scene"] in group)
    return parts


def read_page(tar, tile, suffix, roles):
    f = tar.extractfile(tile + "_" + suffix + ".tif")
    with tifffile.TiffFile(BytesIO(f.read())) as tif:
        assert len(tif.pages) == {"label": 1, "landsat": 6, "s2": 4}[suffix]
        if suffix == "label":
            return tif.pages[0].asarray()[96:480, 96:480]
        a = np.stack([tif.pages[r].asarray() for r in roles])
        assert a.dtype == np.uint16
        if suffix == "s2":
            return (
                a[:, 96:480, 96:480].reshape(len(roles), 128, 3, 128, 3).mean((2, 4)).astype(np.float32)
            )
        return a[:, 32:160, 32:160].astype(np.float32)


def target(a):
    assert a.shape == (384, 384) and np.all((a < 7) | (a == 255))
    bins = a.reshape(8, 48, 8, 48).transpose(0, 2, 1, 3).reshape(64, -1)
    ids = bins.astype(np.int64) + 256 * np.arange(64)[:, None]
    return np.bincount(ids.flatten(), minlength=256 * 64).reshape(64, 256)[:, :7].copy()


def panel(split, context="fit"):
    if split == "audit":
        require_audit()
    elif context != "fit":
        raise ValueError("cannot load a held role before audit or on development locations")
    rows = partition()[split]
    groups = sorted({s for _, s in rows})
    raw = {"L": [], "S": []}
    counts = []
    with tarfile.open(check(TAR, R["archive_sha256"]), mode="r:") as tar:
        for tile, scene in rows:
            for k, suffix in [("L", "landsat"), ("S", "s2")]:
                raw[k].append(read_page(tar, tile, suffix, SENSORS[k][context]))
            counts.append(target(read_page(tar, tile, "label", None)))
    x = {k: torch.from_numpy(np.stack(v)) / 10000 for k, v in raw.items()}
    y = torch.from_numpy(np.stack(counts))
    ix = torch.tensor([groups.index(s) for _, s in rows])
    assert all(t.shape == (len(y), 3, 128, 128) and torch.isfinite(t).all() for t in x.values())
    facts = dict(
        split=split,
        context=context,
        scenes=groups,
        tiles=len(rows),
        memberships=sha256(compact(rows).encode()).hexdigest(),
        tiles_per_scene=ix.bincount().tolist(),
        valid_pixels=int(y.sum()),
        class_support=y.sum((0, 1)).tolist(),
        counts_sha256=sha256(y.numpy().tobytes()).hexdigest(),
        input_sha256={k: sha256(t.numpy().tobytes()).hexdigest() for k, t in x.items()},
    )
    return x, y, ix, facts


def radiometry(x):
    stats = []
    for role in range(4):
        a = torch.cat(
            [
                v[:, SENSORS[k]["fit"].index(role)].reshape(-1)
                for k, v in x.items()
                if role in SENSORS[k]["fit"]
            ]
        ).double()
        stats.append([a.mean(), a.std(correction=0)])
    out = torch.tensor(stats, dtype=torch.float32)
    assert out.shape == (4, 2) and (out[:, 1] > 0).all()
    return out


def normalize(raw, stats, context):
    out = {}
    for k, t in raw.items():
        mu, sigma = stats[SENSORS[k][context]].T
        out[k] = (t - mu[:, None, None]) / sigma[:, None, None]
    return out
