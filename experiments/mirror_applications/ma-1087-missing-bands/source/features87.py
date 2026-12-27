import io
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import tifffile
import torch
from common import CACHE, REF, WORK, P, digest
from model import Generator, features, load_trunk
from scipy.spatial import cKDTree
from spatial import (
    Panel,
    cartesian,
    cell,
    center,
    key,
    member,
    panels,
    pixels,
    select,
    standardize,
)

train = ["", "01", "23", "45", "67"]
fresh = ["02", "36", "147", "0257", "13456"]


def split(z, tr, old):
    pool = CACHE / "eurosat-spatial-val.txt"
    assert digest(pool) == REF["spatial_list_sha256"]["val"]
    tree = cKDTree(np.vstack([tr.coords, old["train"].coords]))
    avoid = set(old["val"].names)
    chosen = []
    for label, c in enumerate(tr.classes):
        names = [
            n[:-4] + ".tif"
            for n in pool.read_text().splitlines()
            if n.rsplit("_", 1)[0] == c
        ]
        n = 0
        for name in sorted(names, key=lambda x: key("108701:" + x)):
            if name in avoid:
                continue
            with tifffile.TiffFile(io.BytesIO(z.read(member(name)))) as t:
                xy = center(t)
            xyz = cartesian(*xy)
            if tree.query(xyz)[0] <= 5:
                continue
            chosen.append((name, label, xyz, cell(*xy)))
            n += 1
            if n == 30:
                break
    names, y, coords, cells = zip(*chosen)
    return Panel(
        list(names),
        np.array(y),
        np.stack(coords),
        list(cells),
        tr.classes,
        float(tree.query(coords)[0].min()),
    )


@torch.inference_mode()
def run(test):
    torch.set_num_threads(3)
    old = panels()
    with zipfile.ZipFile(CACHE / REF["archive"]) as z:
        tr = select(z, "train", 108700, 40)["train"]
        ev = split(z, tr, old) if test else None
    trunk, stats, meta = load_trunk(WORK / "trunk.st")
    assert meta["classes"] == tr.classes
    gen = Generator(WORK / "native.st")
    logs = {
        f: {"bytes": (WORK / f).stat().st_size, "sha": digest(WORK / f)}
        for f in ["native.st", "trunk.st"]
    }
    for tag, p in [("cal", tr), ("fresh", ev)] if test else [("train", tr)]:
        raw = pixels(p)
        logs[tag] = dict(p.facts(), names=p.names, labels=p.labels.tolist(), masks={})
        for m in fresh if test else train:
            bands = [b for i, b in enumerate(P["data"]["train"]) if str(i) not in m]
            x = standardize(raw, bands, stats)
            nm = [meta["centers_nm"][b] for b in bands]
            t = time.perf_counter()
            kernel = gen(nm)
            dt = time.perf_counter() - t
            a, wall = features(trunk, x, kernel)
            assert a.isfinite().all()
            path = CACHE / f"87-{tag}-{m}.pt"
            torch.save(a, path)
            logs[tag]["masks"][m] = {
                "bands": bands,
                "nm": nm,
                "kernel_s": dt,
                "wall": wall,
                "sha": digest(path),
            }
            print(tag, m, a.shape, wall, flush=True)
    Path("runs/" + ("fresh" if test else "dev") + ".json").write_text(
        json.dumps(logs, indent=2)
    )


if __name__ == "__main__":
    run(sys.argv[1] == "fresh")
