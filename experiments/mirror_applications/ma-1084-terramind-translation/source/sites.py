import hashlib
import io
import tarfile
import zipfile

import rasterio
import requests
import torch
import zarr
from native import mods, root


def crop(x):
    j = (x.shape[-1] - 64) // 2
    return torch.tensor(x[..., j : j + 64, j : j + 64].astype("float32"))


def read(m, s):
    p = root / f"84-{m}-{s}.tar.part"
    if not p.exists():
        url = f"https://huggingface.co/datasets/ibm-esa-geospatial/TerraMesh/resolve/ada84038b9d383d44e62fd2ee71a7535e112489e/val/{m}/majortom_shard_{s:06d}.tar"
        with requests.get(
            url, headers={"Range": "bytes=0-8388607"}, stream=True, timeout=90
        ) as r:
            r.raise_for_status()
            assert r.status_code == 200 or r.headers["Content-Range"].startswith(
                "bytes 0-"
            )
            p.write_bytes(r.raw.read(8388608))
    with tarfile.open(p) as t:
        for e in t:
            if e.offset_data + e.size > p.stat().st_size:
                return
            b = t.extractfile(e).read()
            with zipfile.ZipFile(io.BytesIO(b)) as z:
                g = zarr.open({k: z.read(k) for k in z.namelist()}, mode="r")
                yield (
                    dict(
                        name=e.name,
                        sample=str(g["sample"][()]),
                        lat=float(g["center_lat"][()]),
                        lon=float(g["center_lon"][()]),
                        file=str(g["file_id"][0]),
                        sha=hashlib.sha256(b).hexdigest(),
                        bands=list(map(str, g["band"][:])),
                    ),
                    crop(g["bands"][0]),
                )


def sites(s, seen):
    dev = root / "terramind/examples"
    rows = []
    meta = []
    for p in sorted((dev / mods[0]).glob("*.tif")):
        with rasterio.open(p) as f:
            from rasterio.warp import transform

            x, y = f.xy(112, 112)
            lon, lat = transform(f.crs, "EPSG:4326", [x], [y])
            seen.add((round(lat[0], 2), round(lon[0], 2)))
        if not s:
            pair = []
            for m in mods:
                with rasterio.open(dev / m / p.name) as f:
                    pair.append(crop(f.read()))
            rows.append(pair)
            meta.append(p.name)
    if s:
        for (a, x), (b, y) in zip(*(read(m, s) for m in mods)):
            assert (
                a["name"] == b["name"]
                and a["sample"] == b["sample"]
                and abs(a["lat"] - b["lat"]) + abs(a["lon"] - b["lon"]) < 0.001
            ), (a, b)
            key = round(a["lat"], 2), round(a["lon"], 2)
            if key in seen or any(
                p.stem in str([a, b]) for p in (dev / mods[0]).glob("*.tif")
            ):
                continue
            if all(
                t.isfinite().all() and t.min() > -999 and t.std() > 0 for t in [x, y]
            ):
                seen.add(key)
                rows.append([x, y])
                meta.append([a, b])
                if len(rows) == 4:
                    break
    assert len(rows) >= 2
    return [torch.stack(t) for t in zip(*rows)], meta
