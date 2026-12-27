import csv
import hashlib
import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
from safetensors.numpy import load, save
from tiles import fetch, indices, members, root

tasks = ["fys", "vrz", "won", "soc"]


def xy(k):
    return int(k[1:5]), int(k[6:])


def build(test):
    stage = "fresh" if test else "dev"
    ids = {k for i in indices(test) for k, _ in members(i)}
    labels = {}
    with zipfile.ZipFile(root / "lbom.zip") as z:
        name = next(n for n in z.namelist() if n.endswith("scores grid.csv"))
        with z.open(name) as f:
            header = f.readline().decode().strip().split(",")
            for b in f:
                if b",2020," not in b or b[:10].decode() not in ids:
                    continue
                r = dict(zip(header, b.decode().strip().split(",")))
                if all(r[t] != "NA" for t in tasks):
                    assert r["grid_id"] not in labels
                    labels[r["grid_id"]] = [float(r[t]) for t in tasks]
    train = (
        [
            xy(r["id"])
            for r in csv.DictReader(Path("runs/dev.csv").read_text().splitlines())
        ]
        if test
        else []
    )
    seen = set()
    rows = []
    xs = []
    hashes = {}
    start = time.perf_counter()
    for i in indices(test):
        hashes[i] = hashlib.sha256(fetch(i).read_bytes()).hexdigest()
        n = 0
        for k, b in members(i):
            x, y = xy(k)
            if (
                k not in labels
                or k in seen
                or any((x - u) ** 2 + (y - v) ** 2 <= 100 for u, v in train)
            ):
                continue
            with np.load(io.BytesIO(b)) as z:
                a = z["image_data"]
                assert a.shape[0] == 64
                if not np.isfinite(a).all():
                    continue
                xs.append(a.mean((1, 2)).astype("float32"))
                rows.append([k, i, a.shape[1], a.shape[2], *labels[k]])
            seen.add(k)
            n += 1
            if n == 32:
                break
    wall = time.perf_counter() - start
    arr = np.stack(xs)
    blob = save(
        {"xy": np.array([xy(r[0]) for r in rows], dtype=np.int32), "mean": arr},
        metadata={
            "index": "Dutch RD grid units 100m; 2020 AlphaEarth all spatial mean; row lookup"
        },
    )
    start = time.perf_counter()
    d = load(blob)
    assert np.array_equal(d["mean"], arr)
    print(stage, len(rows), len(blob), wall)
    (root / (stage + "86.st")).write_bytes(blob)
    Path("runs/" + stage + ".json").write_text(
        json.dumps(
            {
                "bytes": len(blob),
                "sha": hashlib.sha256(blob).hexdigest(),
                "seconds": wall,
                "range_sha": hashes,
            },
            indent=2,
        )
    )
    with open("runs/" + stage + ".csv", "w") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "range", "h", "w", *tasks])
        w.writerows(rows)


if __name__ == "__main__":
    build(sys.argv[1] == "fresh")
