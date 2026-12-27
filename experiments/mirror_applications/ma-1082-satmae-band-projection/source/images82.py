"""Replay historical selection using metadata and verify each historical name digest."""

import io
import os
import sys
import zipfile
from collections import Counter

import numpy as np
import tifffile
from scipy.spatial import cKDTree
from shared82 import CACHE, OLD, UP, digest, opened, read

os.environ["MA1079_CACHE"] = str(CACHE)
sys.path.append(str(OLD / "source"))
import spatial as geo


def base():
    a = UP["data"]
    assert digest(CACHE / a["archive"]) == a["archive_sha256"]
    for k, h in a["spatial_list_sha256"].items():
        assert digest(CACHE / f"eurosat-spatial-{k}.txt") == h
    with zipfile.ZipFile(CACHE / a["archive"]) as z:
        train = geo.select(z, "train", 107900, 220)["train"]
        val = geo.select(z, "val", 107901, 40, train.classes, [train])["val"]
    return train, val


def subset(p, seed, n):
    idx = []
    for j in range(10):
        ids = np.where(p.labels == j)[0]
        assert len(ids) >= n
        idx += sorted(ids, key=lambda i: geo.key(f"{seed}:{p.names[i]}"))[:n]
    return geo.Panel(
        [p.names[i] for i in idx],
        p.labels[idx],
        p.coords[idx],
        [p.cells[i] for i in idx],
        p.classes,
        None,
    )


def reserve(z, prior):
    opened()
    train, val = prior
    labels = train.classes
    tree = cKDTree(np.vstack((train.coords, val.coords)))
    evaluated = {}
    names = [
        x[:-4] + ".tif"
        for x in (CACHE / "eurosat-spatial-test.txt").read_text().splitlines()
    ]
    for seed, limit, groups, gap, ref in [
        (107910, 75, "AB", 0, ""),
        (107950, 60, "CD", 2, "matched"),
        (107990, 55, "E", 1, "mean_filter"),
    ]:
        targets = {k: [] for k in groups}
        old = {n for p in evaluated.values() for n in p.names}
        prev = (
            cKDTree(np.vstack([p.coords for p in evaluated.values()])) if old else None
        )
        for j, cat in enumerate(labels):
            counts = Counter()
            candidates = [
                n for n in names if n not in old and n.rsplit("_", 1)[0] == cat
            ]
            for name in sorted(candidates, key=lambda s: geo.key(f"{seed}:{s}")):
                if min(counts[k] for k in groups) >= limit:
                    break
                xy = location(z, name)
                cell = geo.cell(*xy)
                k = groups[int(geo.key(f"{seed}:{cell}"), 16) % len(groups)]
                if counts[k] >= limit:
                    continue
                x = geo.cartesian(*xy)
                if tree.query(x)[0] < 5 or (
                    prev is not None and prev.query(x)[0] < gap
                ):
                    continue
                targets[k].append((name, j, x, cell))
                counts[k] += 1
        report = read(OLD / ref / "runs/AUDIT.json")
        for k, items in targets.items():
            p = make(items, labels, tree)
            facts = report["sites"] if k == "E" else report["panels"][k]["sites"]
            assert p.facts()["digest"] == facts["digest"], k
            evaluated[k] = p
    return names, evaluated


def location(z, name):
    with tifffile.TiffFile(io.BytesIO(z.read(geo.member(name)))) as t:
        return geo.center(t)


def make(items, labels, tree):
    n, y, x, c = map(list, zip(*items))
    return geo.Panel(
        n, np.array(y), np.stack(x), c, labels, float(min(tree.query(x)[0]))
    )


def panels(test=False):
    original = base()
    tr, va = [
        subset(p, 108201 + i, n) for i, (p, n) in enumerate(zip(original, [24, 8]))
    ]
    if not test:
        return {"train": tr, "val": va}
    opened()
    tree = cKDTree(np.vstack((tr.coords, va.coords)))
    with zipfile.ZipFile(CACHE / UP["data"]["archive"]) as z:
        names, past = reserve(z, original)
        exclude = {n for p in [tr, va, *past.values()] for n in p.names}
        items = []
        for j, cat in enumerate(tr.classes):
            kept = 0
            for name in sorted(
                [s for s in names if s not in exclude and s.rsplit("_", 1)[0] == cat],
                key=lambda s: geo.key("108203:" + s),
            ):
                xy = location(z, name)
                x = geo.cartesian(*xy)
                if tree.query(x)[0] < 5:
                    continue
                items.append((name, j, x, geo.cell(*xy)))
                kept += 1
                if kept == 40:
                    break
    result = make(items, tr.classes, tree)
    assert not set(result.names) & exclude
    return {"test": result}
