"""Only touch spatial-test imagery through the committed audit gate."""
from collections import Counter, defaultdict
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import io
import zipfile

import numpy as np
from pyproj import Transformer
from scipy.spatial import cKDTree
import tifffile
import torch

from common import CACHE, REF, BANDS, P, check, compact, allow_audit


def key(s):
    return hashlib.sha256(s.encode()).hexdigest()


@lru_cache(maxsize=None)
def transformer(epsg):
    return Transformer.from_crs(epsg, 4326, always_xy=True)


def center(t):
    m = t.geotiff_metadata
    sx, sy, _ = m["ModelPixelScale"]
    cx, cy, _, x, y, _ = m["ModelTiepoint"]
    lon, lat = transformer(int(m["ProjectedCSTypeGeoKey"])).transform(
        x + (32 - cx) * sx, y - (32 - cy) * sy)
    if not (-180 <= lon <= 180 and -90 < lat < 90):
        raise ValueError("unexpected EuroSAT georeference")
    return lon, lat


def cartesian(lon, lat):
    lon, lat = np.deg2rad([lon, lat])
    return 6371.0088 * np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])


def cell(lon, lat):
    return "%d_%d" % (np.floor(lon * 2), np.floor(lat * 2))


def bucket(c):
    return "AB"[int(key("107910:" + c), 16) % 2]


@dataclass
class Panel:
    names: list
    labels: np.ndarray
    coords: np.ndarray
    cells: list
    classes: list
    minimum: float | None

    def facts(self):
        return dict(n=len(self.names), digest=key(compact(self.names)), spatial_cells=len(set(self.cells)),
                    nearest_prior_km=self.minimum,
                    per_class={c: int((self.labels == i).sum()) for i, c in enumerate(self.classes)})


def select(z, split, seed, cap, classes=None, prior=()):
    if split == "test":
        allow_audit()
    path = check(CACHE / f"eurosat-spatial-{split}.txt", REF["spatial_list_sha256"][split])
    items = path.read_text().splitlines()
    assert len(items) == len(set(items))
    grouped = defaultdict(list)
    for name in items:
        grouped[name.rsplit("_", 1)[0]].append(name[:-4] + ".tif")
    if classes is None:
        classes = sorted(grouped.keys())
    assert len(classes) == 10 and set(grouped) <= set(classes)
    prior_names = {x for p in prior for x in p.names}
    tree = cKDTree(np.vstack([p.coords for p in prior])) if prior else None
    panels = ["A", "B"] if split == "test" else [split]
    chosen = {panel: [] for panel in panels}
    for label, c in enumerate(classes):
        counts = Counter()
        for name in sorted(grouped[c], key=lambda x: key(f"{seed}:{x}")):
            if all(counts[p] >= cap for p in panels):
                break
            if name in prior_names:
                raise ValueError("overlapping split ID")
            with tifffile.TiffFile(io.BytesIO(z.read(member(name)))) as t:
                xy = center(t)
            grid = cell(*xy)
            panel = bucket(grid) if split == "test" else split
            if counts[panel] >= cap:
                continue
            xyz = cartesian(*xy)
            if tree is not None and tree.query(xyz)[0] < 5.0:
                continue
            chosen[panel].append((name, label, xyz, grid))
            counts[panel] += 1
    output = {}
    for panel, entries in chosen.items():
        if not entries:
            raise RuntimeError("no eligible sites")
        names, labels, xyz, cells = map(list, zip(*entries))
        coords = np.stack(xyz)
        minimum = None if tree is None else float(np.min(tree.query(coords)[0]))
        output[panel] = Panel(names, np.asarray(labels), coords, cells, classes, minimum)
    return output


def member(name):
    cls = name.rsplit("_", 1)[0]
    return "ds/images/remote_sensing/otherDatasets/sentinel_2/tif/" + cls + "/" + name


def panels(test=False):
    with zipfile.ZipFile(check(CACHE / REF["archive"], REF["archive_sha256"])) as z:
        train = select(z, "train", 107900, 220)["train"]
        val = select(z, "val", 107901, 40, train.classes, [train])["val"]
        out = dict(train=train, val=val)
        if test:
            out.update(select(z, "test", 107910, 75, train.classes, [train, val]))
            assert not set(out["A"].names).intersection(out["B"].names)
            assert not set(out["A"].cells).intersection(out["B"].cells)
        return out


def pixels(panel):
    data = np.empty((len(panel.names), 64, 64, 13), dtype=np.uint16)
    with zipfile.ZipFile(CACHE / REF["archive"]) as z:
        for i, name in enumerate(panel.names):
            arr = tifffile.imread(io.BytesIO(z.read(member(name))))
            if arr.shape != (64, 64, 13) or arr.dtype != np.uint16:
                raise RuntimeError("unexpected MSI band layout")
            data[i] = arr
    return torch.from_numpy(data).permute(0, 3, 1, 2)


def radiometry(raw):
    # Accumulate moments in FP64 in blocks, keeping the raw images as uint16.
    sums = torch.zeros(2, 13, dtype=torch.float64)
    for part in raw.split(48):
        x = part.double()
        sums[0] += x.sum((0, 2, 3))
        sums[1] += x.square().sum((0, 2, 3))
    mu, ex2 = sums / (len(raw)*64*64)
    return torch.stack([mu, (ex2-mu.square()).sqrt()]).float()


def standardize(raw, bands, stats):
    idx = [BANDS.index(b) for b in bands]
    mu, sd = stats[:, idx, None, None]
    # uint16 has no torch advanced indexing implementation on some CPU builds.
    chunks = [(part.float()[:, idx]-mu)/sd for part in raw.split(48)]
    return torch.cat(chunks).contiguous()
