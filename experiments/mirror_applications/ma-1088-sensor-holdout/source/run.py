import csv
import hashlib
import json
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch
from common import WORK, digest, read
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
        {r["scene"] for r in rows}, key=lambda s: sha(("108800:" + s).encode())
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


def maps(src, tgt):
    a = tgt.reshape(-1, 768).double()
    b = src.reshape_as(a).double()

    def ridge(x, y):
        g = x.T @ x
        g.diagonal().add_(0.01 * g.diagonal().mean())
        return torch.linalg.solve(g, x.T @ y)

    q = []
    r = []
    for x, y in zip(a.split(16, 1), b.split(16, 1)):
        u, _, v = torch.linalg.svd(x.T @ y)
        q.append(u @ v)
        r.append(ridge(x, y))
    q = torch.stack(q)
    return {
        k: t.float().contiguous()
        for k, t in {
            "diag": (a * b).sum(0) / a.square().sum(0),
            "block": torch.stack(r),
            "full": ridge(a, b),
            "view": q,
            "transpose": q.mT,
        }.items()
    }


def kernel(src, tgt, m):
    if m is None:
        return tgt
    w, b = tgt
    if m.ndim == 3:
        m = torch.block_diag(*m)
    z = w.reshape(-1, 768)
    return ((z * m if m.ndim == 1 else z @ m).reshape_as(w), b)


def feats(net, x, k):
    return torch.cat([encode(net, b, k) for b in x.split(12)])


@torch.inference_mode()
def run(test, diagnostic=False):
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
        "common": len(blob) + path.stat().st_size,
        "trunk_sha": sha(blob),
        "generator_sha": digest(path),
    }
    del state, blob
    for s, t in [("L", "S"), ("S", "L")]:
        x, y, ix, info = samples(s, False)
        mu = x.mean((0, 2, 3))
        sd = x.std((0, 2, 3))
        start = time.perf_counter()
        src = gen(cfg["sensors"][s])
        z = feats(net, (x - mu[:, None, None]) / sd[:, None, None], src)
        info.update(seconds=time.perf_counter() - start, source=s)
        heads = []
        for seed in [88, 188, 288] if test else [88]:
            p, stats = fit({s: z}, y, 0.001, seed, False)
            heads.append(
                (
                    seed,
                    {
                        "w": p["shared.w"].contiguous(),
                        "b": p["shared.b"],
                        "mu": mu,
                        "sd": sd,
                    },
                    stats["fit_s"],
                )
            )
        entry = {"train": info, "methods": {}}
        log[s] = entry
        if test:
            raw, y, ix, entry["evaluation"] = samples(t, True)
            ref, yr, ir, _ = samples(s, True)
            assert torch.equal(y, yr) and torch.equal(ix, ir)
        else:
            raw = ref = x[:6]
            y = y[:6]
            ix = ix[:6]
        start = time.perf_counter()
        target_k = gen(cfg["sensors"][t])
        entry["generator_s"] = time.perf_counter() - start
        start = time.perf_counter()
        bank = maps(src[0], target_k[0])
        entry["map_fit_s"] = time.perf_counter() - start
        names = ["native", "substitute", *bank, "reference"]
        if diagnostic:
            names.extend(["source_weight", "source_bias"])
        for name in names:
            rec = []
            entry["methods"][name] = rec
            for j, (seed, h, fit_s) in enumerate(heads):
                payload = save(
                    dict(h, **({"map": bank[name]} if name in bank else {})),
                    metadata={"method": name, "source": s, "target": t},
                )
                d = load(payload)
                if not j:
                    start = time.perf_counter()
                    k = (
                        src
                        if name in ["substitute", "reference"]
                        else kernel(src, target_k, d.get("map"))
                    )
                    if name == "source_weight":
                        k = (src[0],target_k[1])
                    if name == "source_bias":
                        k = (target_k[0],src[1])
                    image = ref if name == "reference" else raw
                    a = feats(
                        net,
                        (image - d["mu"][:, None, None]) / d["sd"][:, None, None],
                        k,
                    )
                    wall = time.perf_counter() - start
                    err = float((k[0] - src[0]).norm() / src[0].norm())
                start = time.perf_counter()
                pred = linear(a, d["w"], d["b"]).argmax(-1)
                head_s = time.perf_counter() - start
                assert torch.equal(pred, linear(a, h["w"], h["b"]).argmax(-1))
                cm, _ = confusion(pred, y, ix)
                assert cm.sum() == int(y.sum())
                rec.append(
                    {
                        "seed": seed,
                        "bytes": len(payload),
                        "sha": sha(payload),
                        "fit_s": fit_s,
                        "wall": wall,
                        "head_s": head_s,
                        "error": err,
                        "cm": cm.tolist(),
                    }
                )
            print(s, name, wall, flush=True)
    Path("runs/" + ("swaps" if diagnostic else "fresh" if test else "dev") + ".json").write_text(json.dumps(log))


if __name__ == "__main__":
    run(sys.argv[1] in ("fresh","swaps"),sys.argv[1]=="swaps")
