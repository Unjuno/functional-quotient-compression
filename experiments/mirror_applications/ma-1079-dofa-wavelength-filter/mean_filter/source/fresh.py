"""An additional, purged location set evaluated in paired bands."""
import io
import zipfile
from collections import defaultdict
import numpy as np
from scipy.spatial import cKDTree
import tifffile

from common import CACHE, REF, check
from holdout import sample
from moment import matched, sealed
from spatial import panels, center, cell, member, cartesian, key, Panel


def eligible(x, train, old):
    return train.query(x)[0] >= 5. and old.query(x)[0] >= 1.


def reserve():
    sealed()
    earlier = panels(test=True)
    later = sample()[0]
    a = matched()
    for k in "CD":
        assert later[k].facts() == a["panels"][k]["sites"]
    prior = {**earlier,**later}
    excluded = {n for row in prior.values() for n in row.names}
    train = cKDTree(np.vstack([prior[k].coords for k in ("train","val")]))
    old = cKDTree(np.vstack([prior[k].coords for k in "ABCD"]))
    available = defaultdict(list)
    src = check(CACHE/"eurosat-spatial-test.txt", REF["spatial_list_sha256"]["test"])
    for name in src.read_text().splitlines():
        name = name[:-4]+".tif"
        if name not in excluded:
            available[name.rsplit("_",1)[0]].append(name)
    labels = prior["train"].classes
    chosen = []
    with zipfile.ZipFile(CACHE/REF["archive"]) as z:
        for i, category in enumerate(labels):
            count = 0
            for name in sorted(available[category], key=lambda f:key("107990:"+f)):
                if count>=55:
                    break
                with tifffile.TiffFile(io.BytesIO(z.read(member(name)))) as t:
                    lon, lat = center(t)
                xyz = cartesian(lon,lat)
                if eligible(xyz,train,old):
                    chosen.append((name,i,xyz,cell(lon,lat)))
                    count += 1
    if len(chosen) < 16:
        raise RuntimeError("insufficient sites for a 16-example batch")
    n,y,coordinates,cells = map(list,zip(*chosen))
    assert len(set(n)) == len(n) and set(n).isdisjoint(excluded)
    x = np.array(coordinates)
    output = Panel(n,np.array(y),x,cells,labels,float(train.query(x)[0].min()))
    extra = dict(old_test_minimum_km=float(old.query(x)[0].min()),
                 overlap_ids=len(set(n)&excluded),
                 overlap_cells=len(set(cells)&{c for k in "ABCD" for c in prior[k].cells}))
    return output, extra
