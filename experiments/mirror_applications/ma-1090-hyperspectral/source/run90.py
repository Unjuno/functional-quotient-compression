import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from get90 import root
from kernel90 import WORK, fit, indices, nm, predict
from model import Trunk, features, teacher
from safetensors.torch import load, save


def sha(b):
    return hashlib.sha256(b).hexdigest()


def data(stage):
    d = json.loads(Path("runs/" + stage + "-sites.json").read_text())
    x = np.load(root / (stage + "90.npy"))
    assert sha(x.tobytes()) == d["sha"]
    return torch.tensor(x), torch.tensor([r["y"] for r in d["rows"]]).float()


def probe(z, y, seed):
    i = np.random.default_rng(seed).choice(len(y), int(0.85 * len(y)), replace=False)
    x = z[i].double()
    u = x.mean(0)
    x -= u
    g = x.T @ x
    g.diagonal().add_(0.001 * len(x))
    w = torch.linalg.solve(g, x.T @ y[i].double())
    return {"w": w.float().contiguous(), "b": (y[i].double().mean(0) - u @ w).float()}


@torch.inference_mode()
def main(test, diagnostic=False):
    torch.set_num_threads(3)
    start = time.perf_counter()
    native, bank = fit()
    fit_s = time.perf_counter() - start
    cfg = {
        "dim": 768,
        "input_side": 32,
        "stride": 16,
        "padding": 1,
        "depth": 12,
        "heads": 12,
        "mlp_ratio": 4,
        "eps": 1e-6,
        "indices": indices,
        "threshold": 0.5,
        "labels": list(range(13)),
        "normalization": "slot training moments fill missing mean",
    }
    net = Trunk(cfg).eval()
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
                size=(2, 2),
                mode="bicubic",
                align_corners=False,
            )
            .flatten(2)
            .transpose(1, 2),
        ],
        1,
    )
    common = save(state, metadata={"spec": json.dumps(cfg)})
    net.load_state_dict(load(common))
    tr, y = data("dev")
    x = tr[:, 0]
    mu = x.nanmean((0, 2, 3))
    sd = ((x - mu[:, None, None]) ** 2).nanmean((0, 2, 3)).sqrt()

    def norm(x, p):
        return ((x - p["mu"][:, None, None]) / p["sd"][:, None, None]).nan_to_num()

    z, train_s = features(net, norm(x, {"mu": mu, "sd": sd}), native(nm(0)))
    heads = []
    for seed in [90, 190, 290] if test else [90]:
        h = save(dict(probe(z, y, seed), mu=mu, sd=sd))
        heads.append(load(h))
    stage = "fresh" if test else "dev"
    a, _ = data(stage)
    log = {
        "common": len(common),
        "common_sha": sha(common),
        "calibration": Path("bands.csv").stat().st_size,
        "head": len(h),
        "fit_s": fit_s,
        "train_s": train_s,
        "rows": [],
    }
    if diagnostic:
        w, bias = native(nm(0))
        bank["central"] = dict(w=w, bias=bias)
        bank["linear_native_bias"] = bank["linear"]
        bank["native_central_bias"] = bank["linear"]
    for j, off in enumerate([-1, 1] if test else [0]):
        inp = norm(a[:, j], heads[0])
        wl = nm(off)
        for k in ["native", *bank]:
            if k == "native":
                path = WORK / "native.st"
                n = path.stat().st_size
                digest = sha(path.read_bytes())
            else:
                b = save(
                    {u: v.contiguous() for u, v in bank[k].items()},
                    metadata={"method": k},
                )
                n = len(b)
                digest = sha(b)
                d = load(b)
            start = time.perf_counter()
            if k == "central":
                kernel = d["w"], d["bias"]
            elif k.endswith("_bias"):
                n += (WORK / "native.st").stat().st_size
                u, v = native(wl)
                l, b0 = predict("linear", d, wl)
                kernel = (l, v) if k == "linear_native_bias" else (u, b0)
            else:
                kernel = native(wl) if k == "native" else predict(k, d, wl)
            gen = time.perf_counter() - start
            f, wall = features(net, inp, kernel)
            if k == "native":
                ref = kernel[0]
                baseline = f
            assert f.isfinite().all()
            start = time.perf_counter()
            pred = [(f @ p["w"] + p["b"] > 0.5).int() for p in heads]
            head_s = (time.perf_counter() - start) / len(heads)
            log["rows"].append(
                {
                    "method": k,
                    "offset": off,
                    "nm": wl,
                    "stem": n,
                    "sha": digest,
                    "rmse": float((kernel[0] - ref).square().mean().sqrt()),
                    "drift": float((f - baseline).norm() / baseline.norm()),
                    "gen_s": gen,
                    "wall": wall,
                    "head_s": head_s,
                    "pred": [t.tolist() for t in pred],
                }
            )
            print(k, off, n, flush=True)
    Path("runs/" + ("diagnostic" if diagnostic else stage) + ".json").write_text(
        json.dumps(log)
    )


if __name__ == "__main__":
    main(sys.argv[1] in ("fresh", "diagnostic"), sys.argv[1] == "diagnostic")
