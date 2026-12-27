import base64
import datetime
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
import torch
from io83 import CAT, LOG, MEDIA, OLD, D, allowed, digest, read, sha, write


def plan():
    assert digest(OLD) == D["previous"]
    for f, h in D["catalog"].items():
        assert digest(CAT / f) == h
    old = [r for part in read(OLD)["sites"].values() for r in part]
    excluded = {r["id"] for r in old}
    dates = {r["event"]: r["dates"] for r in old}
    rows = {}
    for k in ["S1", "S2", "Label"]:
        for obj in read(CAT / (k + ".json"))["items"]:
            name = Path(obj["name"]).name.removesuffix("_" + k + "Hand.tif")
            if name not in excluded:
                rows.setdefault(name, {})[k] = obj
    result = {}
    for split in ["train", "dev", "test", "confirm"]:
        sites = []
        if split == "confirm":
            for item in result["test"]:
                del rows[item["id"]]
        for event, n in D[split].items():
            a, b = [datetime.date.fromisoformat(dates[event][k]) for k in ("s1", "s2")]
            gap = abs((a - b).days)
            assert gap <= 2
            picks = sorted(
                (x for x in rows if x.startswith(event + "_")),
                key=lambda x: sha(("MA1083:" + x).encode()),
            )[:n]
            assert len(picks) == n
            for x in picks:
                assert len(rows[x]) == 3
                sites.append(
                    {
                        "id": x,
                        "event": event,
                        "dates": dates[event],
                        "gap": gap,
                        "files": rows[x],
                    }
                )
        result[split] = sites
    assert len({s["id"] for p in result.values() for s in p} - excluded) == 170
    return result


def path(obj):
    return MEDIA / Path(obj["name"]).name


def fetch(arg):
    split, obj = arg
    allowed(split)
    f = path(obj)
    for trial in range(5):
        try:
            if f.exists():
                b = f.read_bytes()
            else:
                r = requests.get(
                    D["url"] + obj["name"].removeprefix("v1.1/"),
                    params={"generation": obj["generation"]},
                    timeout=(12, 60),
                )
                r.raise_for_status()
                b = r.content
            assert (
                len(b) == int(obj["size"])
                and base64.b64encode(hashlib.md5(b).digest()).decode() == obj["md5Hash"]
            )
            if not f.exists():
                tmp = f.with_suffix(".part")
                tmp.write_bytes(b)
                tmp.replace(f)
            return f.name, sha(b)
        except requests.RequestException:
            if trial == 4:
                raise
            time.sleep(2**trial)


def assemble(split, panel="test"):
    allowed(split)
    records = plan()
    if (LOG / "INPUTS.json").exists():
        assert read(LOG / "INPUTS.json") == records
    else:
        assert split == "train"
        write(LOG / "INPUTS.json", records)
    if panel != "test":
        assert split == "test" and panel == "confirm"
    rows = records[panel if split == "test" else split]
    tasks = [(split, obj) for r in rows for obj in r["files"].values()]
    with ThreadPoolExecutor(6) as pool:
        hashes = dict(pool.map(fetch, tasks))
    print("verified", split, len(hashes), flush=True)
    data = []
    coords = []
    for row in rows:
        bounds = []
        sample = {}
        for k, obj in row["files"].items():
            with rasterio.open(path(obj)) as src:
                assert src.crs.to_epsg() == 4326 and src.width == src.height == 512
                bounds.append(tuple(src.bounds))
                sample[k] = src.read(
                    window=((224, 288), (224, 296 if k == "S2" else 288))
                )
                xy = src.transform * (256, 256)
        assert np.ptp(bounds, axis=0).max() <= 1e-8
        coords.append(list(xy))
        data.append(sample)
    s1, s2, y = [
        torch.from_numpy(np.stack([a[k] for a in data])) for k in ["S1", "S2", "Label"]
    ]
    assert (
        s1.shape[1:] == (2, 64, 64)
        and s2.shape[1:] == (13, 64, 72)
        and y.shape[1:] == (1, 64, 64)
    )
    assert torch.isin(y.long(), torch.arange(-1, 2)).all()
    raw = {
        "s1": torch.nan_to_num(s1.float(), posinf=0.0, neginf=0.0),
        "s2": torch.cat([s2[:, :10].float(), s2[:, 11:].float()], 1),
        "y": y[:, 0].long(),
    }
    assert torch.isfinite(raw["s2"]).all()
    return raw, {
        "centers": coords,
        "files": hashes,
        "events": [r["event"] for r in rows],
        "days": [r["gap"] for r in rows],
        "counts": torch.bincount(raw["y"].flatten() + 1, minlength=3).tolist(),
    }


def distance(a, b):
    def xyz(points):
        lon, lat = np.deg2rad(points).T
        return np.stack(
            [np.cos(lon) * np.cos(lat), np.sin(lon) * np.cos(lat), np.sin(lat)], 1
        )

    return float(
        np.linalg.norm(xyz(a)[:, None] - xyz(b)[None], axis=2).min() * 6371.0088
    )


def perturb(raw, events, cond):
    a, b = raw["s1"], raw["s2"]
    if cond == "shift":
        return a, b[:, :, :, 8:]
    b = b[:, :, :, :64]
    if cond == "mismatch":
        ids = np.arange(len(a))
        for e in set(events):
            group = np.where(np.array(events) == e)[0]
            ids[group] = np.roll(group, 1)
        assert (ids != np.arange(len(a))).all()
        return a, b[ids]
    if cond.startswith("noise"):
        seed = 108310 + int(cond[-1])
        f = np.random.default_rng(seed).gamma(4, 0.25, tuple(a.shape))
        a = a + torch.from_numpy(10 * np.log10(f)).float()
    else:
        assert cond == "clean"
    return a, b


if __name__ == "__main__":
    for split in ("train", "dev"):
        raw, r = assemble(split)
        print(split, r["counts"], flush=True)
