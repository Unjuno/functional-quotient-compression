import hashlib
from time import perf_counter

import torch
from images82 import geo, panels
from shared82 import LOCK, LOG, OPEN, TAGS, WORK, load, read, save, write
from spectral import Encoder, effective, export, parity, prepare, project
from torch.nn import functional as F


def sha(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def score(y, pred):
    c = torch.bincount(10 * y + pred, minlength=100).reshape(10, 10)
    f = 2 * c.diag().double() / (c.sum(0) + c.sum(1)).clamp_min(1)
    return {
        "macro_f1": float(f.mean()),
        "accuracy": float(c.diag().sum() / len(y)),
        "f1": f.tolist(),
        "confusion": c.tolist(),
    }


def ridge(x, y, reg):
    mu = x.double().mean(0).float()
    a = F.normalize(x - mu).double()
    rhs = F.one_hot(y, 10).double()
    w = a.T @ torch.linalg.solve(
        a @ a.T + reg * torch.eye(len(a), dtype=torch.float64), rhs
    )
    return {"mu": mu, "w": w.float()}


def predict(x, head):
    return (F.normalize(x - head["mu"]) @ head["w"]).argmax(1)


def choose(x, y, v, t):
    scores = {
        str(r): score(t, predict(v, ridge(x, y, r)))["macro_f1"]
        for r in [0.001, 0.01, 0.1, 1, 10]
    }
    return float(max(scores, key=scores.get)), scores


def ids(y, seed):
    if seed == 0:
        return torch.arange(len(y))
    gen = torch.Generator().manual_seed(seed)
    return torch.cat(
        [
            torch.where(y == k)[0][torch.randperm(24, generator=gen)[:16]]
            for k in range(10)
        ]
    )


def extract(enc, x, d, tag, ref):
    t = perf_counter()
    out = []
    errors = torch.zeros(2, 2, dtype=torch.float64)
    max_diff = 0
    for i, b in enumerate(x.split(4)):
        z = project(b, d, tag)
        expected = project(b, ref, "native")
        if i == 0:
            for g, idx in enumerate([[0, 1, 2, 6], [3, 4, 5, 7], [8, 9]]):
                check = (
                    F.conv2d(b[:, idx], effective(d, tag, g), d["bias"][g], stride=8)
                    .flatten(2)
                    .transpose(1, 2)
                )
                max_diff = max(max_diff, float((z[:, g] - check).abs().max()))
                torch.testing.assert_close(z[:, g], check, atol=2e-4, rtol=3e-5)
        errors[0] += (z[:, :2] - expected[:, :2]).double().square().sum((0, 2, 3))
        errors[1] += expected[:, :2].double().square().sum((0, 2, 3))
        out.append(enc.run(z, tag))
    feat = torch.cat(out)
    return feat, {
        "seconds": perf_counter() - t,
        "sha256": sha(feat),
        "activation_rel": (errors[0] / errors[1]).sqrt().tolist(),
        "folded_max": max_diff,
        "kernel_rel": [
            float(
                torch.linalg.norm(effective(d, tag, g) - ref["weights"][g])
                / torch.linalg.norm(ref["weights"][g])
            )
            for g in range(2)
        ],
    }


def fit_heads(tag, x, y, v, t, reg, folder=WORK):
    result = {}
    for seed in (0, 108211, 108212, 108213):
        idx = ids(y, seed)
        model = ridge(x[idx], y[idx], reg)
        if tag == "reverse":
            rec = read(LOG / "dev-view.json")["heads"][str(seed)]["file"]
        else:
            rec = save(
                folder / f"{tag}-{seed}.st", model, {"rule": "center_L2_linear_argmax"}
            )
        state, _ = load(rec, folder)
        result[str(seed)] = {
            "file": rec,
            "validation": score(t, predict(v, state)),
            "examples": len(idx),
            "index": sha(idx),
        }
    return result


@torch.inference_mode()
def development():
    assert not LOCK.exists() and not OPEN.exists()
    started = perf_counter()
    parts = panels()
    tr, va = parts.values()
    c, patches = export(tr.classes)
    enc = Encoder(c)
    a, b = [geo.pixels(p) for p in parts.values()]
    x = prepare(torch.cat((a, b)), enc.stats)
    y, t = [torch.tensor(p.labels) for p in (tr, va)]
    ref = load(patches["native"])[0]
    r = {
        "common": c,
        "patches": patches,
        "images": {
            k: dict(**p.facts(), names=p.names, cells=p.cells) for k, p in parts.items()
        },
        "parity": {},
        "records": {},
    }
    for tag in ["native", "heads16"]:
        r["parity"][tag] = parity(x[:2], enc, ref, tag)
    print("parity", r["parity"], flush=True)
    for tag in TAGS:
        d, _ = load(patches[tag])
        z, trace = extract(enc, x, d, tag, ref)
        if tag == "native":
            reg, r["curve"] = choose(z[: len(y)], y, z[len(y) :], t)
            r["reg"] = reg
        features = save(WORK / f"dev-{tag}.st", {"features": z}, {"tag": tag})
        h = fit_heads(tag, z[: len(y)], y, z[len(y) :], t, reg)
        record = {"trace": trace, "heads": h, "features": features}
        write(LOG / f"dev-{tag}.json", record)
        r["records"][tag] = record
        print(tag, reg, h["0"]["validation"]["macro_f1"], trace["seconds"], flush=True)
    r["seconds"] = perf_counter() - started
    write(LOG / "DEVELOPMENT.json", r)


if __name__ == "__main__":
    development()
