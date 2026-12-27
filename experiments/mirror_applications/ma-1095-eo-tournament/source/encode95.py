import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import rasterio
import torch
from common import WORK, check
from model import Generator, Trunk, teacher
from panel95 import fetch, panel, root
from rasterio.warp import transform
from safetensors.torch import load, save

sys.path.insert(0, str(root / "terratorch/terratorch/models/backbones"))
from prithvi_mae import PrithviViT

waves = {
    "L30": [480, 560, 650, 870, 1610, 2200],
    "S30": [490, 560, 665, 865, 1610, 2190],
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


@torch.no_grad()
def main(test):
    torch.set_num_threads(3)
    stage = "fresh" if test else "dev"
    cfg = json.loads(Path("config.json").read_text())["pretrained_cfg"]
    p = PrithviViT(**cfg).eval()
    path = check(
        root / "Prithvi_EO_V2_tiny_TL.pt",
        "d47326db9bad502b611f73e3e3f3a0e68b7b82640d67c22c795417f7209f8d70",
    )
    p.load_state_dict(
        {
            k[8:]: v
            for k, v in torch.load(path, map_location="cpu", weights_only=True).items()
            if k.startswith("encoder.")
        }
    )
    b = save(
        p.state_dict(),
        metadata={
            "spec": json.dumps(
                [cfg, "HLS x10000 center48 year doy lat lon mean patches"]
            )
        },
    )
    prices = {"prithvi": (len(b), sha(b))}
    p.load_state_dict(load(b))
    spec = {
        "dim": 768,
        "input_side": 48,
        "stride": 16,
        "padding": 1,
        "depth": 12,
        "heads": 12,
        "mlp_ratio": 4,
        "eps": 1e-6,
        "waves": waves,
        "mean": cfg["mean"],
        "std": cfg["std"],
        "scale": 10000,
    }
    d = Trunk(spec).eval()
    state = {
        k: v
        for k, v in teacher().state_dict().items()
        if not k.startswith("patch_embed.")
    }
    pos = state["pos_embed"]
    state["pos_embed"] = torch.cat(
        [
            pos[:, :1],
            torch.nn.functional.interpolate(
                pos[:, 1:].transpose(1, 2).reshape(1, 768, 14, 14),
                size=(3, 3),
                mode="bicubic",
                align_corners=False,
            )
            .flatten(2)
            .transpose(1, 2),
        ],
        1,
    )
    b = save(state, metadata={"spec": json.dumps(spec)})
    d.load_state_dict(load(b))
    path = check(
        WORK / "native.st",
        "1289664789b04fcf483c6338b7fc90533ee1423511274695bf829e8fe7557dcc",
    )
    gen = Generator(path)
    prices["dofa"] = (len(b) + path.stat().st_size, sha(b))
    del state, b
    report = {}
    for m in waves:
        rows = [r for r in panel(test) if r["Satellite"] == m]
        xs = []
        loc = []
        days = []
        for r in rows:
            with rasterio.open(fetch(r)) as f:
                lon, lat = transform(
                    f.crs, "EPSG:4326", *[[v] for v in f.transform * (25, 25)]
                )
                loc.append([lat[0], lon[0]])
                days.append([[int(r["year"]), int(r["doy"])]])
                xs.append(f.read(masked=True)[:, 1:49, 1:49].filled(np.nan))
        x = torch.tensor(np.stack(xs)).float()
        dates = torch.tensor(days).float()
        coords = torch.tensor(loc).float()
        for k in ["prithvi", "dofa"] + (["substitute"] if test else []):

            def run(k=k, x=x, m=m, dates=dates, coords=coords):
                z = (
                    (x * 10000 - torch.tensor(cfg["mean"])[:, None, None])
                    / torch.tensor(cfg["std"])[:, None, None]
                ).nan_to_num()
                if k == "prithvi":
                    return torch.cat(
                        [
                            p.forward_features(
                                z[i : i + 32].unsqueeze(2),
                                dates[i : i + 32],
                                coords[i : i + 32],
                            )[-1][:, 1:].mean(1)
                            for i in range(0, len(z), 32)
                        ]
                    )
                kernel = gen(
                    waves[m if k == "dofa" else ("L30" if m == "S30" else "S30")]
                )
                return torch.cat([d(a, *kernel) for a in z.split(32)])

            ref = run()
            start = time.perf_counter()
            out = run()
            wall = time.perf_counter() - start
            assert torch.equal(ref, out) and out.isfinite().all()
            name = k + m
            np.save(root / (stage + "95" + name + ".npy"), out.numpy())
            report[name] = {
                "wall": wall,
                "n": len(x),
                "price": prices["prithvi" if k == "prithvi" else "dofa"],
                "sha": sha(out.numpy().tobytes()),
                "chips": [r["Chip"] for r in rows],
            }
            print(name, wall, flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1] == "fresh")
