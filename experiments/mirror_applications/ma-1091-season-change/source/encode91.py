import csv
import hashlib
import json
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from get90 import get, root
from safetensors.torch import load, save

sys.path.insert(0, str(root / "terratorch/terratorch/models/backbones"))
from prithvi_mae import PrithviViT


def sha(b):
    return hashlib.sha256(b).hexdigest()


def gap(a, b):
    d = abs(a.timetuple().tm_yday - b.timetuple().tm_yday)
    return min(d, 366 - d)


def pairs(ds, valid):
    years = {}
    for j in np.where(valid)[0]:
        years.setdefault(ds[j].year, []).append(int(j))
    first = [v[0] for v in years.values()]
    out = [(i, j) for i in first for j in first if i < j]
    candidates = [
        (gap(ds[i], ds[j]), i, j) for v in years.values() for i in v for j in v if i < j
    ]
    if candidates and max(candidates)[0] >= 60:
        out.append(max(candidates)[1:])
    return out


@torch.no_grad()
def run(test):
    torch.set_num_threads(3)
    cfg = json.loads(Path("config.json").read_text())["pretrained_cfg"]
    net = PrithviViT(**cfg).eval()
    p = root / "Prithvi_EO_V2_tiny_TL.pt"
    assert (
        sha(p.read_bytes())
        == "d47326db9bad502b611f73e3e3f3a0e68b7b82640d67c22c795417f7209f8d70"
    )
    net.load_state_dict(
        {
            k[8:]: v
            for k, v in torch.load(p, map_location="cpu", weights_only=True).items()
            if k.startswith("encoder.")
        }
    )
    bands = {
        int(r["release_index"]): float(r["wavelength_nm"])
        for r in csv.DictReader(Path("bands.csv").read_text().splitlines())
        if r["kept"] == "1"
    }
    idx = [
        min(bands, key=lambda j: abs(bands[j] - x))
        for x in [490, 560, 665, 865, 1610, 2190]
    ]
    blob = save(
        net.state_dict(),
        metadata={
            "spec": json.dumps(
                {
                    "config": cfg,
                    "bands": idx,
                    "scale": 10000,
                    "size": 32,
                    "dates": 2,
                    "policy": "mean four patches per date; year doy lat lon; missing to mean",
                }
            )
        },
    )
    net.load_state_dict(load(blob))
    rows = []
    xs = []
    loc = []
    days = []
    f = pq.ParquetFile(get(test))
    for b in f.iter_batches(
        batch_size=8,
        columns=[
            "window_id",
            "block10km",
            "lat",
            "lon",
            "dates",
            "labels_date",
            "cube",
            "qc_ok",
        ],
    ):

        def col(k, b=b):
            return b.column(b.schema.get_field_index(k))

        a = col("cube")
        while hasattr(a, "flatten"):
            a = a.flatten()
        a = a.to_numpy(zero_copy_only=False).reshape(-1, 14, 155, 32, 32)
        for n in range(len(b)):
            ds = [date.fromisoformat(v) if v else None for v in col("dates")[n].as_py()]
            lab = col("labels_date")[n].as_py()
            for i, j in pairs(ds, col("qc_ok")[n].as_py()):
                z = a[n, [i, j]][:, idx].astype(np.float32)
                if not np.isfinite(z).any((2, 3)).all():
                    continue
                assert ds[i] <= ds[j] and min(lab[i] + lab[j]) >= 0
                rows.append(
                    {
                        "window": col("window_id")[n].as_py(),
                        "block": col("block10km")[n].as_py(),
                        "before": str(ds[i]),
                        "after": str(ds[j]),
                        "gap": gap(ds[i], ds[j]),
                        "cross": ds[i].year != ds[j].year,
                        "y": int(lab[i] != lab[j]),
                    }
                )
                xs.append(z)
                loc.append([col(k)[n].as_py() for k in ["lat", "lon"]])
                days.append([[ds[h].year, ds[h].timetuple().tm_yday] for h in (i, j)])
    x = torch.tensor(np.stack(xs)).transpose(1, 2)
    x = (
        (x * 10000 - torch.tensor(cfg["mean"])[:, None, None, None])
        / torch.tensor(cfg["std"])[:, None, None, None]
    ).nan_to_num()
    start = time.perf_counter()
    z = torch.cat(
        [
            net.forward_features(
                x[i : i + 32],
                torch.tensor(days[i : i + 32]).float(),
                torch.tensor(loc[i : i + 32]),
            )[-1][:, 1:]
            .reshape(-1, 2, 4, 192)
            .mean(2)
            for i in range(0, len(x), 32)
        ]
    )
    wall = time.perf_counter() - start
    assert len(z) == len(rows) and z.isfinite().all()
    stage = "fresh" if test else "dev"
    np.save(root / (stage + "91.npy"), z.numpy())
    info = {
        "encoder": len(blob),
        "sha": sha(blob),
        "features": sha(z.numpy().tobytes()),
        "wall": wall,
        "idx": idx,
    }
    print(info, len(rows), sum(r["y"] for r in rows))
    Path("runs/" + stage + ".json").write_text(json.dumps(dict(info, rows=rows)))


if __name__ == "__main__":
    run(sys.argv[1] == "fresh")
