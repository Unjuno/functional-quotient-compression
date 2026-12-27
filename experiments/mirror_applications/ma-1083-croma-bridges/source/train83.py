from time import perf_counter

import torch
from bridge83 import export, install, joint, moments, restore, stems, verify_native
from data83 import assemble, distance, perturb
from io83 import LOCK, LOG, OPEN, ROOT, TAGS, WORK, load, read, save, write
from torch.nn import functional as F


def blocks(y):
    return y.reshape(-1, 8, 8, 8, 8).transpose(2, 3).reshape(-1, 64, 64)


def solve(x, y, r):
    counts = blocks(y).ge(0).sum(-1).flatten().double()
    water = blocks(y).eq(1).sum(-1).flatten().double()
    z = x.flatten(0, 1)
    mean = z.double().mean(0).float()
    a = F.normalize(z - mean, dim=-1).double()
    avg = (a.T @ counts) / counts.sum()
    base = water.sum() / counts.sum()
    a = a - avg
    lhs = a.T @ (a * counts[:, None]) + r * torch.eye(a.shape[1], dtype=torch.double)
    rhs = a.T @ (water - counts * base)
    w = torch.linalg.solve(lhs, rhs)
    return {"mean": mean, "w": w.float(), "bias": (base - avg @ w).float()}


def classify(x, h):
    return F.normalize(x - h["mean"], dim=-1) @ h["w"] + h["bias"] >= h["threshold"]


def confusion(y, p):
    lab = blocks(y)
    ids = 2 * lab.clamp_min(0) + p[..., None].long()
    return torch.stack(
        [((ids == v) & (lab >= 0)).sum((1, 2)) for v in range(4)], 1
    ).reshape(-1, 2, 2)


def stats(c):
    c = c.double()
    d = c.diagonal(dim1=-2, dim2=-1)
    i = d / (c.sum(-1) + c.sum(-2) - d).clamp_min(1)
    return torch.stack([i.mean(-1), i[..., 1]], -1)


def metrics(c):
    v = stats(c.sum(0))
    return {"miou": v[0].item(), "water": v[1].item()}


def choose(a, y, b, t):
    rows = []
    for reg in [0.01, 0.1, 1.0, 10.0]:
        h = solve(a, y, reg)
        for th in [0.25, 0.4, 0.5, 0.6]:
            h["threshold"] = torch.tensor(th)
            rows.append(
                dict(reg=reg, threshold=th, **metrics(confusion(t, classify(b, h))))
            )
    return max(rows, key=lambda row: row["miou"]), rows


def encode(net, a, b, stats):
    parts = [
        stems(net, x, y, stats) for x, y in zip(a.split(4), b.split(4), strict=True)
    ]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def fused(net, st):
    return torch.cat(
        [
            joint(net, {"x": x, "y": y})
            for x, y in zip(st["x"].split(4), st["y"].split(4), strict=True)
        ]
    )


def bank(rec, folder=WORK):
    d, m = load(rec, folder)
    assert rec["file"] == m["tag"] + ".st"
    return d


@torch.inference_mode()
def fit(folder=WORK):
    start = perf_counter()
    parts = [assemble(k) for k in ["train", "dev"]]
    media = {k: t for k, (_, t) in zip(["train", "dev"], parts, strict=True)}
    assert all(
        media[k] == read(ROOT / "incident/runs/FIT.json")["media"][k] for k in media
    )
    geo = distance(media["train"]["centers"], media["dev"]["centers"])
    assert geo >= 100
    y, t = [x["y"] for x, _ in parts]
    p = [perturb(x, v["events"], "clean") for x, v in parts]
    common, banks, reports = export(moments(*p[0]), folder)
    print("export", common["bytes"], flush=True)
    net, cal = restore(common, folder)
    install(net, bank(banks["native"], folder), "native")
    parity = verify_native(net, cal, p[0][0][:2], p[0][1][:2])
    print("parity", parity, flush=True)
    features = [encode(net, a, b, cal) for a, b in p]
    result = {}
    for tag in TAGS:
        tick = perf_counter()
        install(net, bank(banks[tag], folder), tag)
        a, b = [fused(net, z) for z in features]
        if tag == "native":
            opt, curve = choose(a, y, b, t)
            print("selected", opt, flush=True)
        if tag == "transpose":
            rec = result["view"]["head"]
        else:
            h = solve(a, y, opt["reg"])
            h["threshold"] = torch.tensor(opt["threshold"])
            rec = save(folder / (tag + "-probe.st"), h, {"op": "center_l2_ridge_ge"})
        head = load(rec, folder)[0]
        z = b.double() - head["mean"].double()
        reference = (z @ head["w"].double()) >= (
            head["threshold"].double() - head["bias"].double()
        ) * z.norm(dim=-1).clamp_min(1e-12)
        assert torch.equal(reference, classify(b, head))
        result[tag] = {
            "head": rec,
            "dev": metrics(confusion(t, classify(b, head))),
            "train": metrics(confusion(y, classify(a, head))),
            "seconds": perf_counter() - tick,
        }
        print(tag, result[tag]["dev"], banks[tag]["bytes"], flush=True)
    return {
        "media": media,
        "minimum_km": geo,
        "common": common,
        "banks": banks,
        "connectors": reports,
        "parity": parity,
        "selection": opt,
        "curve": curve,
        "records": result,
        "wall": perf_counter() - start,
    }


if __name__ == "__main__":
    assert not LOCK.exists() and not OPEN.exists()
    write(LOG / "FIT.json", fit())
