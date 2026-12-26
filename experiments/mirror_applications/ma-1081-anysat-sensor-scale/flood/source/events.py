"""Public metadata determines the samples. Fetch only the selected generations after admission."""

import argparse
import base64
import datetime as dt
import hashlib
import itertools
import math
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
import torch
from bundle import load, store
from contract import atomic, digest, read, sha, write
from frozen import CAT, LOG, MEDIA, WORK, D, allowed, developing, init
from geography import fetch

LAYERS = ["S1", "S2", "Label"]
API = "https://storage.googleapis.com/storage/v1/b/sen1floods11/o"


def collect():
    info = fetch(
        D["url"] + "Sen1Floods11_Metadata.geojson", CAT / "metadata.geojson", D["meta_sha256"]
    )
    rows = [x["properties"] for x in read(info)["features"]]
    props = {x["location"]: x for x in rows}
    records = {}
    for layer in LAYERS:
        p = CAT / (layer + ".json")
        if not p.exists():
            pre = "v1.1/data/flood_events/HandLabeled/" + layer + "Hand/"
            resp = requests.get(
                API,
                params={
                    "prefix": pre,
                    "maxResults": "1000",
                    "fields": "nextPageToken,items(name,size,generation,md5Hash,crc32c)",
                },
                timeout=40,
            )
            resp.raise_for_status()
            atomic(p, resp.content)
        j = read(p)
        assert "nextPageToken" not in j and len(j["items"]) == 446
        for obj in j["items"]:
            key = Path(obj["name"]).name.removesuffix("_" + layer + "Hand.tif")
            assert len(key.split("_")) == 2 and key.split("_")[1].isdigit()
            rel = (
                "data/flood_events/HandLabeled/" + layer + "Hand/" + key + "_" + layer + "Hand.tif"
            )
            assert obj["name"] == "v1.1/" + rel
            records.setdefault(key, {})[layer] = {
                "path": rel,
                "generation": obj["generation"],
                "bytes": int(obj["size"]),
                "md5": obj["md5Hash"],
                "crc32c": obj["crc32c"],
            }
    assert len(records) == 446 and all(len(x) == 3 for x in records.values())
    events = {k.split("_")[0] for k in records}
    assert events == set(D["train"] + D["dev"] + D["test"] + ["Mekong"])
    sel = {}
    for split in ["train", "dev", "test"]:
        sel[split] = []
        for name in D[split]:
            src = props[name]
            dates = {
                s: dt.datetime.strptime(src[s + "_date"], "%Y/%m/%d").date() for s in D["sensors"]
            }
            assert abs((dates["s1"] - dates["s2"]).days) <= 2
            keys = sorted(
                (k for k in records if k.startswith(name + "_")),
                key=lambda k: sha(("MA1081-FLOOD:" + k).encode()),
            )
            n = D["n"][split]
            assert len(keys) >= n
            for k in keys[:n]:
                sel[split].append(
                    {
                        "id": k,
                        "event": name,
                        "orbit": src["orbit"],
                        "dates": {s: t.isoformat() for s, t in dates.items()},
                        "days": {s: t.timetuple().tm_yday for s, t in dates.items()},
                        "objects": records[k],
                    }
                )
    assert len({x["id"] for group in sel.values() for x in group}) == 148
    return {"experiment_id": "MA-1081 AM-01", "metadata": digest(info), "sites": sel}


def plan():
    p = LOG / "INPUTS.json"
    if not p.is_file():
        developing()
        write(p, collect())
    return read(p)


def path(split, obj):
    allowed(split)
    loc = MEDIA / Path(obj["path"]).name
    if not loc.is_file():
        for attempt in range(5):
            try:
                r = requests.get(
                    D["url"] + obj["path"],
                    params={"generation": obj["generation"]},
                    timeout=(10, 50),
                )
                r.raise_for_status()
                content = r.content
                integrity(content, obj)
                atomic(loc, content)
                break
            except (requests.RequestException, ValueError):
                if attempt == 4:
                    raise
                time.sleep(2**attempt)
    integrity(loc.read_bytes(), obj)
    return loc


def integrity(content, obj):
    # The provider publishes a standard object-integrity checksum for each generation.
    h = base64.b64encode(hashlib.md5(content, usedforsecurity=False).digest()).decode()
    if len(content) != obj["bytes"] or h != obj["md5"]:
        raise ValueError("GCS generation or length mismatch")


def acquire(split):
    allowed(split)
    rows = plan()["sites"][split]
    todo = [obj for row in rows for obj in row["objects"].values()]
    print(
        split,
        len(rows),
        "sites",
        len(todo),
        "objects",
        sum(x["bytes"] for x in todo),
        "bytes",
        flush=True,
    )
    with ThreadPoolExecutor(6) as pool:
        paths = list(pool.map(lambda o: path(split, o), todo))
    assert len(set(paths)) == len(todo)
    return {p.name: digest(p) for p in paths}


def channels(s, raw):
    z = torch.from_numpy(raw.astype(np.float32))
    if s == "s1":
        assert z.shape == (2, 24, 24)
        z = torch.nan_to_num(z)
        ratio = (z[0] / (z[1] + 1.0e-10)).clamp(-10000.0, 10000.0)
        return torch.cat([z, ratio[None]])
    assert s == "s2" and z.shape == (13, 24, 24)
    return z[[1, 2, 3, 4, 5, 6, 7, 8, 11, 12]]


def read_site(split, row):
    result = {}
    windows = []
    centers = []
    for layer, obj in row["objects"].items():
        with rasterio.open(path(split, obj)) as src:
            assert src.crs.to_epsg() == 4326 and src.width == src.height == 512
            windows.append(tuple(src.bounds))
            centers.append(src.transform * (256, 256))
            a = src.read(window=((244, 268), (244, 268)))
        if layer == "Label":
            assert a.shape == (1, 24, 24) and np.isin(a, [-1, 0, 1]).all()
            result["y"] = torch.tensor(a[0], dtype=torch.long)
        else:
            s = layer.lower()
            result[s] = channels(s, a)[None]
            assert torch.isfinite(result[s]).all()
    err = float(np.ptp(windows, axis=0).max())
    if err > 1e-8:
        raise ValueError(f"alignment {row['id']} {err}")
    return result, centers[0], err


def km(a, b):
    x, y = map(math.radians, a)
    u, v = map(math.radians, b)
    h = math.sin((y - v) / 2) ** 2 + math.cos(y) * math.cos(v) * math.sin((x - u) / 2) ** 2
    return 12742 * math.asin(math.sqrt(h))


def assemble(split, dest=WORK):
    allowed(split)
    hashes = acquire(split)
    sites = plan()["sites"][split]
    obs = [read_site(split, row) for row in sites]
    points = [list(x[1]) for x in obs]
    assert len(set(map(tuple, points))) == len(sites)
    arrays = {key: torch.stack([x[0][key] for x in obs]) for key in ["y", "s1", "s2"]}
    for s in D["sensors"]:
        arrays[s + "_dates"] = torch.tensor([[x["days"][s]] for x in sites])
    arrays["events"] = torch.tensor([D[split].index(x["event"]) for x in sites])
    details = {}
    for idx, name in enumerate(D[split]):
        labels = arrays["y"][arrays["events"] == idx]
        details[name] = {str(k): int((labels == k).sum()) for k in [-1, 0, 1]}
    rec = store(dest / f"images-{split}.st", arrays, split=split, ids=[x["id"] for x in sites])
    return {
        "bundle": rec,
        "hashes": hashes,
        "event_counts": details,
        "coordinates": points,
        "max_bounds_error_deg": max(x[2] for x in obs),
    }


def gap(parts, test):
    return {
        s: min(km(a, b) for a, b in itertools.product(parts[s]["coordinates"], test["coordinates"]))
        for s in ["train", "dev"]
    }


def inputs(split, part, folder=WORK):
    allowed(split)
    arrays, header = load(part["bundle"], folder)
    assert header == {"split": split, "ids": [x["id"] for x in plan()["sites"][split]]}
    return arrays


if __name__ == "__main__":
    init()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["index", "fetch", "check"])
    args = parser.parse_args()
    if args.action == "index":
        print({k: len(v) for k, v in plan()["sites"].items()})
    elif args.action == "fetch":
        developing()
        for s in ["train", "dev"]:
            print("verified", len(acquire(s)), flush=True)
    else:
        assert plan() == collect()
