"""Deterministic spatial selection. Test pixels are inaccessible until AM-02 freeze."""
from collections import Counter, defaultdict
import io
import zipfile

import numpy as np
import tifffile
from scipy.spatial import cKDTree

from common import CACHE, REF, get, digest, check
from shared import HERE, TRACE, PAID, verify_freeze
from spatial import panels, member, cell, center, cartesian, key, Panel


def assign(grid):
    return "CD"[int(key("107950:"+grid), 16) % 2]


def allowed(xyz, training, previous):
    return training.query(xyz)[0] >= 5 and previous.query(xyz)[0] >= 2


def sample():
    verify_freeze()
    marker = get(TRACE/"AUDIT_OPENED.json")
    if marker.get("freeze_sha256") != digest(HERE/"FREEZE.json") or marker.get("audit_opened") is not True:
        raise RuntimeError("missing matched audit marker")
    old = panels(test=True)
    for k in "AB":
        assert old[k].facts() == PAID["panels"][k]["sites"]
    excluded = {n for p in old.values() for n in p.names}
    training = cKDTree(np.vstack([old[k].coords for k in ("train","val")]))
    previous = cKDTree(np.vstack([old[k].coords for k in "AB"]))
    names = check(CACHE/"eurosat-spatial-test.txt", REF["spatial_list_sha256"]["test"]).read_text().splitlines()
    groups = defaultdict(list)
    for item in names:
        name = item[:-4]+".tif"
        if name not in excluded:
            groups[name.rsplit("_",1)[0]].append(name)
    picked = {"C": [], "D": []}
    labels = old["train"].classes
    with zipfile.ZipFile(CACHE/REF["archive"]) as z:
        for j, label in enumerate(labels):
            cnt = Counter()
            for name in sorted(groups[label], key=lambda s: key("107950:"+s)):
                if min(cnt["C"], cnt["D"]) >= 60:
                    break
                with tifffile.TiffFile(io.BytesIO(z.read(member(name)))) as t:
                    loc = center(t)
                grid = cell(*loc)
                target = assign(grid)
                xyz = cartesian(*loc)
                if cnt[target] < 60 and allowed(xyz, training, previous):
                    picked[target].append((name, j, xyz, grid))
                    cnt[target] += 1
    result, extra = {}, {}
    for k in "CD":
        if not picked[k]:
            raise RuntimeError("no sites left")
        n, y, coords, grids = map(list, zip(*picked[k]))
        xyz = np.array(coords)
        result[k] = Panel(n, np.array(y), xyz, grids, labels, float(training.query(xyz)[0].min()))
        extra[k] = dict(nearest_old_test_km=float(previous.query(xyz)[0].min()),
                        old_image_overlap=len(set(n)&excluded),
                        old_cells_in_common=len(set(grids)&(set(old["A"].cells)|set(old["B"].cells))))
        assert extra[k]["old_image_overlap"] == 0
    assert set(result["C"].cells).isdisjoint(result["D"].cells)
    return result, extra
