import csv
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from common import WORK, read
from model import Generator, Trunk
from readout import confusion, fit
from safetensors.torch import load, save
from scenes import read_page, target
from settings import DEST, INDEX, SENSORS, TAR, R, check
from spectral import encode
from torch.nn.functional import linear


def sha(b):
    return hashlib.sha256(b).hexdigest()


def samples(k, test):
    rows = list(
        csv.DictReader(check(INDEX, R["index_sha256"]).read_text().splitlines())
    )
    groups = sorted(
        {r["scene"] for r in rows}, key=lambda s: sha(("109300:" + s).encode())
    )
    groups = groups[18:] if test else groups[:18]
    xs = []
    ys = []
    ids = []
    tiles = []
    with tarfile.open(TAR, "r:") as tar:
        for r in rows:
            if r["scene"] not in groups:
                continue
            name = r["tile"]
            tiles.append(name)
            ids.append(groups.index(r["scene"]))
            xs.append(read_page(tar, name, {"L": "landsat", "S": "s2"}[k], range(4)))
            ys.append(target(read_page(tar, name, "label", None)))
    return (
        torch.tensor(np.stack(xs)) / 10000,
        torch.tensor(np.stack(ys)),
        torch.tensor(ids),
        {"groups": groups, "tiles": tiles},
    )


families = ["tie", "gain", "free", "view"]
budgets = [0, 64, 256, 512, 1024]


def transform(a, m):
    if m.ndim == 1:
        return a * m
    return torch.einsum("nbi,bij->nbj", a.reshape(-1, 48, 16), m).reshape_as(a)


def mapping(a, b, k):
    if k == "tie":
        return {}
    x, y = a.double(), b.double()
    if k == "gain":
        return {"m": ((x * y).sum(0) / x.square().sum(0)).float()}
    x, y = [z.reshape(-1, 48, 16).transpose(0, 1) for z in [x, y]]
    h = x.mT @ y
    if k == "free":
        m = torch.linalg.solve(x.mT @ x, h)
    else:
        u, _, v = torch.linalg.svd(h)
        m = u @ v
    return {"m": m.float()}


def build(a, b, k, n):
    d = mapping(a, b, k)
    h = transform(a, d["m"]) if d else a
    if n:
        delta = b - h
        i = delta.square().sum(1).argsort(descending=True)[:n]
        d.update(index=i.short(), private=delta[i])
    return d


def recover(d):
    a = d["source"]
    h = transform(a, d["m"]) if "m" in d else a.clone()
    if "index" in d:
        h[d["index"].long()] += d["private"]
    return h


def stress(a):
    g = torch.randn(a.shape, generator=torch.Generator().manual_seed(109300)).double()
    x = a.double()
    g -= x * (g * x).sum() / x.square().sum()
    g *= x.norm() / g.norm()
    return {str(r): (r * x + (1 - r * r) ** 0.5 * g).float() for r in [1, 0.5, 0]}


def encode_all(net, x, w, b):
    start = time.perf_counter()
    z = torch.cat([encode(net, v, (w.reshape(4, -1), b)) for v in x.split(12)])
    return z, time.perf_counter() - start


def pair(test):
    x, y, ix, info = samples("L", test)
    z, t, it, _ = samples("S", test)
    assert torch.equal(y, t) and torch.equal(ix, it)
    return x, z, y, ix, info


@torch.inference_mode()
def run(test):
    torch.set_num_threads(3)
    check(TAR, R["archive_sha256"])
    state, _ = read(
        check(
            DEST / "trunk.st",
            "f2c92a66c6707df8dc88fd99adb3b4893cc5cf1292cb69b43c7f728b1f3ff169",
        )
    )
    del state["radiometry"]
    cfg = {
        "dim": 768,
        "input_side": 128,
        "stride": 16,
        "padding": 1,
        "depth": 12,
        "heads": 12,
        "mlp_ratio": 4,
        "eps": 1e-6,
        "sensors": {k: d["nm"] for k, d in SENSORS.items()},
        "scale": 10000,
        "pooling": "patch",
        "labels": list(range(7)),
    }
    blob = save(state, metadata={"config": json.dumps(cfg)})
    net = Trunk(cfg).eval()
    net.load_state_dict(load(blob))
    path = check(
        WORK / "native.st",
        "1289664789b04fcf483c6338b7fc90533ee1423511274695bf829e8fe7557dcc",
    )
    gen = Generator(path)
    log = {
        "trunk": len(blob),
        "sha": sha(blob),
        "generator": path.stat().st_size,
        "rows": [],
    }
    del blob, state
    a, ba = gen(cfg["sensors"]["L"])
    b, bb = gen(cfg["sensors"]["S"])
    a, b = a.reshape(-1, 768), b.reshape(-1, 768)
    x, z, y, ix, log["train"] = pair(False)
    p = torch.cat([x, z])
    mu = p.mean((0, 2, 3))
    sd = p.std((0, 2, 3))

    def norm(v):
        return (v - mu[:, None, None]) / sd[:, None, None]

    if test:
        u, v, t, it, log["eval"] = pair(True)
    else:
        u, v, t, it = x[:3], z[:3], y[:3], ix[:3]
    left, log["train_left"] = encode_all(net, norm(x), a, ba)
    ref, log["eval_left"] = encode_all(net, norm(u), a, ba)
    for condition, target_w in dict(real=b, **stress(a)).items():
        right, train_s = encode_all(net, norm(z), target_w, bb)
        heads = []
        for seed in [93, 193, 293] if test else [93]:
            h, stats = fit({"L": left, "S": right}, y, 0.001, seed, False)
            heads.append(
                (
                    seed,
                    {
                        "w": h["shared.w"].contiguous(),
                        "b": h["shared.b"],
                        "mu": mu,
                        "sd": sd,
                    },
                    stats["fit_s"],
                )
            )
        variants = (
            [("independent", 0)]
            + ([("native", 0)] if condition == "real" else [])
            + [(k, n) for k in families for n in budgets]
        )
        for k, n in variants:
            start = time.perf_counter()
            part = {} if k in ("independent", "native") else build(a, target_w, k, n)
            if k != "native":
                part.update(source=a, ba=ba, bb=bb)
            if k == "independent":
                part["target"] = target_w
            map_s = time.perf_counter() - start
            records = []
            for j, (seed, h, fit_s) in enumerate(heads):
                payload = save(
                    {name: value.contiguous() for name, value in {**part, **h}.items()},
                    metadata={"method": k},
                )
                d = load(payload)
                if not j:
                    start = time.perf_counter()
                    if k == "native":
                        w, bias = gen(cfg["sensors"]["S"])
                        w = w.reshape(-1, 768)
                    else:
                        w = d["target"] if k == "independent" else recover(d)
                        bias = d["bb"]
                    rebuild = time.perf_counter() - start
                    error = float((w - target_w).norm() / target_w.norm())
                    feat, wall = encode_all(
                        net,
                        (v - d["mu"][:, None, None]) / d["sd"][:, None, None],
                        w,
                        bias,
                    )
                start = time.perf_counter()
                pred = linear(feat, d["w"], d["b"]).argmax(-1)
                head_s = time.perf_counter() - start
                cm, _ = confusion(pred, t, it)
                lcm, _ = confusion(linear(ref, d["w"], d["b"]).argmax(-1), t, it)
                records.append(
                    {
                        "seed": seed,
                        "fit_s": fit_s,
                        "head_s": head_s,
                        "sha": sha(payload),
                        "extra": len(payload)
                        + (path.stat().st_size if k == "native" else 0),
                        "cm": cm.tolist(),
                        "left": lcm.tolist(),
                    }
                )
            log["rows"].append(
                {
                    "condition": condition,
                    "cos": float(
                        torch.nn.functional.cosine_similarity(
                            a.flatten(), target_w.flatten(), dim=0
                        )
                    ),
                    "method": k,
                    "n": n,
                    "train_s": train_s,
                    "map_s": map_s,
                    "wall": wall,
                    "rebuild": rebuild,
                    "error": error,
                    "records": records,
                }
            )
            print(condition, k, n, error, wall, flush=True)
            Path("runs/" + ("fresh" if test else "dev") + ".json").write_text(
                json.dumps(log)
            )


if __name__ == "__main__":
    run(sys.argv[1] == "fresh")
