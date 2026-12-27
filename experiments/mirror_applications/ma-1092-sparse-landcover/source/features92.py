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
    avoid = set(old["val"].names) | set(
        json.loads(next(Path("..").glob("ma-1087*/runs/fresh.json")).read_text())[
            "fresh"
        ]["names"]
    )
    chosen = []
    for label, c in enumerate(tr.classes):
        names = [
            n[:-4] + ".tif"
            for n in pool.read_text().splitlines()
            if n.rsplit("_", 1)[0] == c
        ]
        n = 0
        for name in sorted(names, key=lambda x: key("109201:" + x)):
            if name in avoid:
                continue
            with tifffile.TiffFile(io.BytesIO(z.read(member(name)))) as t:
                xy = center(t)
            xyz = cartesian(*xy)
            if tree.query(xyz)[0] <= 5:
                continue
            chosen.append((name, label, xyz, cell(*xy)))
            n += 1
            if n == 40:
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
    p = ev if test else tr
    bands = P["data"]["train"]
    x = standardize(pixels(p), bands, stats)
    nm = [meta["centers_nm"][b] for b in bands]
    start = time.perf_counter()
    a, _ = features(trunk, x, gen(nm))
    stage = "fresh" if test else "dev"
    logs.update(
        seconds=time.perf_counter() - start,
        names=p.names,
        labels=p.labels.tolist(),
        facts=p.facts(),
        nm=nm,
    )
    path = CACHE / (stage + "92.pt")
    torch.save(a, path)
    logs["sha"] = digest(path)
    Path("runs/" + stage + ".json").write_text(json.dumps(logs))


if __name__ == "__main__":
    run(sys.argv[1] == "fresh")
