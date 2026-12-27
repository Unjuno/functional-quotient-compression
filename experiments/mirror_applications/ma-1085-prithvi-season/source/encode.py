import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
from data import cache, fetch, root, rows
from rasterio.warp import transform
from safetensors.torch import load, save

sys.path.insert(0, str(root / "terratorch/terratorch/models/backbones"))
from prithvi_mae import PrithviViT


@torch.no_grad()
def encode(test):
    cfg = json.loads(Path("config.json").read_text())["pretrained_cfg"]
    net = PrithviViT(**cfg).eval()
    d = torch.load(
        root / "Prithvi_EO_V2_tiny_TL.pt", map_location="cpu", weights_only=True
    )
    state = {k[8:]: v for k, v in d.items() if k.startswith("encoder.")}
    net.load_state_dict(state)
    blob = save(
        net.state_dict(),
        metadata={
            "config": json.dumps(cfg),
            "input": "reflectance x10000 center48; masked pixels to mean; year,doy,lat,lon; mean last patches",
        },
    )
    net.load_state_dict(load(blob))
    a = rows(test)
    xs = []
    coords = []
    dates = []
    invalid = []
    for r in a:
        with rasterio.open(fetch(r)) as f:
            lon, lat = transform(
                f.crs, "EPSG:4326", *[[v] for v in f.transform * (25, 25)]
            )
            coords.append([lat[0], lon[0]])
            x = f.read(masked=True)[:, 1:49, 1:49]
            invalid.append(int(np.ma.count_masked(x)))
            xs.append(
                (
                    (x * 10000 - np.array(cfg["mean"])[:, None, None])
                    / np.array(cfg["std"])[:, None, None]
                ).filled(0)
            )
            dates.append([[int(r["year"]), int(r["doy"])]])
    x = torch.tensor(np.array(xs), dtype=torch.float32).unsqueeze(2)

    def run():
        return torch.cat(
            [
                net.forward_features(
                    x[j : j + 32],
                    torch.tensor(dates[j : j + 32]).float(),
                    torch.tensor(coords[j : j + 32]),
                )[-1][:, 1:].mean(1)
                for j in range(0, len(a), 32)
            ]
        )

    ref = run()
    t = time.perf_counter()
    z = run()
    wall = time.perf_counter() - t
    assert torch.equal(ref, z) and torch.isfinite(z).all()
    stage = "fresh" if test else "dev"
    torch.save(z, cache / (stage + ".pt"))
    log = {
        "bytes": len(blob),
        "sha": hashlib.sha256(blob).hexdigest(),
        "wall": wall,
        "masked": sum(invalid),
        "n": len(a),
        "features": hashlib.sha256(z.numpy().tobytes()).hexdigest(),
    }
    print(log)
    Path("runs/" + stage + ".json").write_text(json.dumps(log, indent=2))


if __name__ == "__main__":
    encode(sys.argv[1] == "fresh")
