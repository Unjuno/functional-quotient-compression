"""Pinned restaurant panel with interaction-disjoint splits and a hidden diagonal."""
import csv
from dataclasses import dataclass
import hashlib
import io
import json
import os
from pathlib import Path
import urllib.request
from zipfile import ZipFile

import torch

ROOT = Path(__file__).resolve().parents[1]
P = json.loads((ROOT / "PROTOCOL.json").read_text())
CACHE = Path(os.environ.get("MA1071_CACHE", ROOT.parents[3] / "mirror-cache" / "ma1071"))
TASKS = P["data"]["tasks"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def corpus():
    if CACHE.resolve().is_relative_to(ROOT.parents[2]):
        raise ValueError("use a cache outside the repository")
    CACHE.mkdir(exist_ok=True, parents=True, mode=0o700)
    path = CACHE / "restaurants.zip"
    if not path.exists():
        raw = urllib.request.urlopen(P["data"]["url"], timeout=90).read()
        assert hashlib.sha256(raw).hexdigest() == P["data"]["sha256"]
        path.write_bytes(raw)
    assert path.stat().st_size == P["data"]["size"] and sha(path) == P["data"]["sha256"]
    return ZipFile(path)


def band(lat):
    return int(lat >= 20.5) + int(lat >= 23)


def partition(keys, regions):
    unique = set(keys)
    assert len(unique) == len(keys), "interaction keys must be unique"
    lookup = {}
    for region in range(3):
        def digest(pair):
            return hashlib.sha256(("MA1071|" + "|".join(pair)).encode("ascii")).digest()
        group = sorted((k for k in unique if regions[k[1]] == region), key=digest)
        assert len(group) >= 4
        for i, key in enumerate(group):
            lookup[key] = "train" if i < 3*len(group)//5 else "dev" if i < 3*len(group)//4 else "audit"
    return lookup


def outcomes(raw, region, split, full=False):
    if full and split == "dev":
        raise ValueError("no hidden development labels")
    labels = []
    for task, name in enumerate(TASKS):
        if region == task and not full:
            labels.append(-1)
        else:
            level = int(raw[name])
            assert level in (0,1,2)
            labels.append(int(level == 2))
    return labels


def encode_context(user, place, r):
    levels = {"low":-1, "medium":0, "high":1, "?":0}
    a, b = place["price"], user["budget"]
    return [int(r == k) for k in range(3)] + [levels[a], levels[b], int(a == b and a != "?"),
                                             int(place["franchise"] == "t"), int(place["area"] == "open")]


@dataclass
class Panel:
    x: torch.Tensor
    y: torch.Tensor
    r: torch.Tensor
    items: torch.Tensor

    def __len__(self):
        return len(self.x)

    def summary(self):
        return {"rows":len(self), "region_rows":[int((self.r==i).sum()) for i in range(3)],
                "cells":{f"{i}{j}": {"n":len(y),"positives":int(y.sum())}
                         for i in range(3) for j in range(3)
                         if len(y := self.y[(self.r==i) & (self.y[:,j]>=0),j])}}


def read(split, *, frozen=False, full=False):
    assert split in {"train","dev","audit"}
    if split == "audit" or full:
        if not frozen:
            raise PermissionError("sealed until freeze")
        from run import check_freeze
        check_freeze()
    if split == "audit":
        full = True
    with corpus() as archive:
        def rows(filename):
            with io.TextIOWrapper(archive.open(filename + ".csv"), encoding="latin1") as f:
                yield from csv.DictReader(f)
        users = {u["userID"]:u for u in rows("userprofile")}
        places = {p["placeID"]:p for p in rows("geoplaces2")}
        regions = {key:band(float(p["latitude"])) for key,p in places.items()}
        items = torch.tensor(sorted(map(int, places)),dtype=torch.int32)
        assert len(items)==130 and len(users)==138
        keys = [(e["userID"], e["placeID"]) for e in rows("rating_final")]
        block = partition(keys, regions)
        x, y, region = [], [], []
        for event in rows("rating_final"):
            uid, pid = event["userID"], event["placeID"]
            if block[uid,pid] != split:
                continue
            assert uid.startswith("U") and 1001 <= int(uid[1:]) <= 1138
            r = regions[pid]
            feat = encode_context(users[uid],places[pid],r)
            x.append([int(uid[1:]),int(pid)] + feat)
            y.append(outcomes(event, r, split, full))
            region.append(r)
    panel = Panel(torch.tensor(x, dtype=torch.int32),torch.tensor(y,dtype=torch.float32),
                  torch.tensor(region),items)
    assert (panel.y.ge(0).sum(1) == (3 if full else 2)).all()
    return panel
