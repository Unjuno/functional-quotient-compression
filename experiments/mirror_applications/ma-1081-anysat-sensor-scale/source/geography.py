"""Plan using geographic and date metadata only. Freeze remote content hashes without imagery."""

import argparse
import datetime
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from contract import (
    ALL,
    CACHE,
    DATA,
    LOCK,
    LOG,
    OPEN,
    TRAIN,
    D,
    P,
    allowed,
    atomic,
    check,
    digest,
    read,
    sha,
    upstream,
    write,
)

ROOT = "https://huggingface.co/datasets/" + D["repo"] + "/resolve/" + D["revision"] + "/"
API = (
    "https://huggingface.co/api/datasets/"
    + D["repo"]
    + "/revision/"
    + D["revision"]
    + "?blobs=true"
)


def fetch(url, p, h, size=None):
    if p.exists():
        return check(p, h, size)
    p.parent.mkdir(exist_ok=True, parents=True)
    for i in range(5):
        temp = p.with_name(p.name + ".part")
        try:
            with requests.get(
                url + ("?download=true" if i % 2 == 0 else ""), stream=True, timeout=(15, 90)
            ) as response:
                if response.status_code != 200:
                    raise ValueError(str(response.status_code))
                with temp.open("wb") as f:
                    for block in response.iter_content(2**20):
                        f.write(block)
            check(temp, h, size).replace(p)
            return p
        except (ValueError, requests.RequestException) as exc:
            if i == 4:
                raise RuntimeError(
                    "Download failed: " + p.name + " " + type(exc).__name__
                ) from None
            time.sleep(1.75**i)


def meta():
    p = fetch(ROOT + "metadata.geojson", CACHE / "pastis.geojson", D["metadata_sha256"])
    j = read(p)
    assert j["crs"]["properties"]["name"].endswith("2154")
    records = j["features"]
    assert len(records) == 2433
    return records


def points(g):
    if isinstance(g[0], list):
        for a in g:
            yield from points(a)
    else:
        yield g


def selection(records):
    parts = {"train": [], "dev": [], "test": []}
    selected = {k: [] for k in parts}
    tiles = ["t30uxv", "t31tfm"]
    for split, areas, folds, n in [
        ("train", tiles, [1, 2, 3], 36),
        ("dev", tiles, [4], 10),
        ("test", ["t31tfj", "t32ulu"], [5], 32),
    ]:
        for tile in areas:
            m = 0
            for f in sorted(
                records, key=lambda r: sha(("MA1081:" + str(r["properties"]["ID_PATCH"])).encode())
            ):
                r = f["properties"]
                if r["TILE"] != tile or r["Fold"] not in folds:
                    continue
                xy = tuple(
                    (min(a) + max(a)) * 0.5
                    for a in zip(*points(f["geometry"]["coordinates"]), strict=True)
                )
                assert len(xy) == 2
                if any(math.dist(xy, other) < 4500 for other in parts[split]):
                    continue
                if split == "dev" and any(math.dist(xy, other) < 12000 for other in parts["train"]):
                    continue
                parts[split].append(xy)
                selected[split].append(r)
                m += 1
                if m == n:
                    break
            assert m == n
    gaps = {
        a + "_" + b: min(math.dist(x, y) for x in parts[a] for y in parts[b] if x != y)
        for a, b in [
            ("train", "dev"),
            ("train", "test"),
            ("dev", "test"),
            ("train", "train"),
            ("dev", "dev"),
            ("test", "test"),
        ]
    }
    assert min(gaps["train_test"], gaps["dev_test"]) >= 120000
    assert len({r["ID_PATCH"] for rows in selected.values() for r in rows}) == 156
    return selected, gaps


def dates(r, sensor):
    field = "dates-" + D["sensors"][sensor]["source"]

    def day(d):
        return (
            datetime.datetime.strptime(str(d), "%Y%m%d").date() - datetime.date(2018, 9, 1)
        ).days

    order = [day(r[field][str(i)]) for i in range(len(r[field]))]
    idx = [min(range(len(order)), key=lambda i: abs(order[i] - day(d))) for d in D["dates"]]
    assert len(set(idx)) == 4
    return {"frames": len(order), "index": idx, "days": [order[i] for i in idx]}


def catalog():
    p = CACHE / "hf-PASTIS-HD.json"
    if not p.is_file():
        r = requests.get(API, timeout=60)
        if r.status_code != 200:
            raise ValueError(r.status_code)
        atomic(p, r.content)
    j = read(p)
    assert j["sha"] == D["revision"] and j["id"] == D["repo"]
    files = {r["rfilename"]: r for r in j["siblings"]}

    def item(k):
        row = files[k]
        return {"file": k, "bytes": row["size"], "sha256": row["lfs"]["sha256"]}

    result, gaps = selection(meta())
    out = {}
    for split, rows in result.items():
        out[split] = []
        for r in rows:
            uid = r["ID_PATCH"]
            avail = {"target": item(f"ANNOTATIONS/TARGET_{uid}.npy")}
            for s in ALL if split == "test" else TRAIN:
                code = D["sensors"][s]["source"]
                if s == "spot":
                    name = "PASTIS_SPOT6_RVB_1M00_2019"
                    avail[s] = item(f"DATA_SPOT/{name}/{name.removeprefix('PASTIS_')}_{uid}.tif")
                else:
                    avail[s] = {**item(f"DATA_{code}/{code}_{uid}.npy"), **dates(r, s)}
            out[split].append(
                {"patch": uid, "fold": r["Fold"], "tile": r["TILE"], "objects": avail}
            )
    return {
        "experiment_id": P["experiment_id"],
        "revision": D["revision"],
        "min_distances_m": gaps,
        "sites": out,
    }


def index():
    f = LOG / "INPUTS.json"
    if f.exists():
        return read(f)
    if LOCK.exists() or OPEN.exists():
        raise RuntimeError("pinned index required")
    result = catalog()
    write(f, result)
    return result


def weight():
    w = upstream()
    path = fetch(
        "https://huggingface.co/" + w["repo"] + "/resolve/" + w["rev"] + "/" + w["file"],
        CACHE / "AnySat.pth",
        w["sha256"],
        w["size"],
    )
    return path


def path_for(split, sensor, item):
    allowed(split, None if sensor == "target" else sensor)
    result = DATA / item["file"]
    return check(result, item["sha256"], item["bytes"])


def obtain(split):
    allowed(split)
    records = index()["sites"][split]

    def get_one(s, x):
        allowed(split, None if s == "target" else s)
        return fetch(ROOT + x["file"], DATA / x["file"], x["sha256"], x["bytes"])

    todo = [(s, x) for row in records for s, x in row["objects"].items()]
    print(
        split,
        len(records),
        "sites",
        len(todo),
        "objects",
        sum(v["bytes"] for _, v in todo),
        flush=True,
    )
    with ThreadPoolExecutor(5) as ex:
        jobs = [ex.submit(get_one, s, x) for s, x in todo]
        for i, f in enumerate(as_completed(jobs), 1):
            f.result()
            if i % 24 == 0:
                print(split, i, flush=True)
    print(split, "verified", len(todo), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["index", "development", "test", "check", "weights"])
    stage = parser.parse_args().stage
    if stage == "index":
        print(index()["min_distances_m"])
    elif stage == "weights":
        print(weight())
    elif stage == "development":
        for key in ["train", "dev"]:
            obtain(key)
    elif stage == "test":
        obtain("test")
    else:
        assert read(LOG / "INPUTS.json") == catalog()
        print(digest(LOG / "INPUTS.json"))
