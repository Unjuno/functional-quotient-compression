import json
import sys
import time
from pathlib import Path

import torch
from run import (
    build,
    forward,
    imports,
    install,
    load,
    mods,
    prep,
    save,
    sha,
    sites,
    solve,
)

methods = ["native", "shared96", "view"]


def stats(a, m):
    k = a.mod_name_mapping[m]
    return a.pretraining_mean[k], a.pretraining_std[k]


def norm(a, m, x):
    mu, sd = stats(a, m)
    return (x - mu) / sd


def occlude(x, mu):
    x = x.clone()
    x[:, :, 16:48, 16:48] = mu
    return x


def design(x):
    return torch.cat([x, torch.ones_like(x[:, :1])], 1).movedim(1, -1)


def fit(x, y):
    z = design(x).flatten(0, 2).double()
    b = y.movedim(1, -1).flatten(0, 2).double()
    g = z.T @ z
    g.diagonal()[:-1].add_(len(z) * 0.001)
    return torch.linalg.solve(g, z.T @ b).float().contiguous(), y.mean((0, 2, 3))


def error(x):
    return x.abs().mean((1, 2, 3))


def center(x):
    return x - x.mean((2, 3), keepdim=True)


def evaluate(p, y, aff, mean):
    return {
        "mae": error(p - y),
        "mismatch": error(p - y.roll(1, 0)),
        "detail": error(center(p) - center(y)),
        "constant_detail": error(center(y)),
        "affine": error(aff - y),
        "mean": error(mean[None, :, None, None] - y),
        "center": error((p - y)[:, :, 16:48, 16:48]),
    }


def draws(a, i, x, s):
    predictions = []
    wall = 0
    for seed in (109400 + s, 209400 + s):
        image, tok, _, seconds = forward(a, i, x, seed)
        predictions.append(norm(a, mods[i], image))
        wall += seconds
        assert tok.numel() == len(x) * 16
    u, v = predictions
    return (u + v) / 2, error(u - v), wall


def prior():
    d = json.loads(next(Path("..").glob("ma-1084*/runs/fresh.json")).read_text())
    return {
        (round(a["lat"], 2), round(a["lon"], 2))
        for pairs in d["sites"].values()
        for a, b in pairs
    }


@torch.inference_mode()
def main(test):
    torch.set_num_threads(3)
    cfg = json.loads(Path("PROTOCOL.json").read_text())
    stage = "fresh" if test else "development"
    reg = imports()
    models = [build(reg, i) for i in range(2)]
    common, size, tables = prep(models)
    bank = solve(tables)
    seen = prior() if test else set()
    panel = {s: sites(s, seen) for s in cfg[stage]["worlds_or_seeds"]}
    report = {
        "sites": {s: p[1] for s, p in panel.items()},
        "common": size,
        "sha": sha(common),
        "rows": [],
        "bundles": {},
    }
    for k in methods:
        blob = save(bank[k], metadata={"method": k})
        reload_s, _ = install(models, common, blob)
        file = Path("runs/" + k + ".st")
        if not test:
            state = {}
            for i, a in enumerate(models):
                x, y = [
                    norm(a, mods[j], torch.cat([p[0][j] for p in panel.values()]))
                    for j in (1 - i, i)
                ]
                state["w" + str(i)], state["m" + str(i)] = fit(x, y)
                scores = []
                for s, (pair, _) in panel.items():
                    _, u, wall = draws(a, i, pair[1 - i], s)
                    scores.extend(u.tolist())
                state["t" + str(i)] = torch.tensor(scores).median().reshape(1)
            file.write_bytes(
                save(
                    state,
                    metadata={
                        "policy": "mean of 2; reject disagreement > lower median; affine fallback",
                        "method": k,
                    },
                )
            )
        paid = file.read_bytes()
        d = load(paid)
        report["bundles"][k] = {
            "bytes": size + len(blob) + len(paid),
            "aux": len(paid),
            "aux_sha": sha(paid),
            "factor_sha": sha(blob),
            "reload_s": reload_s,
            "thresholds": [d["t" + str(i)].item() for i in range(2)],
        }
        if not test:
            print(k, report["bundles"][k], flush=True)
            continue
        for s, (pair, _) in panel.items():
            for i, a in enumerate(models):
                src = mods[1 - i]
                x = pair[1 - i]
                j = str(i)
                for shifted in [False, True]:
                    inp = occlude(x, stats(a, src)[0]) if shifted else x
                    p, u, wall = draws(a, i, inp, s)
                    start = time.perf_counter()
                    aff = (design(norm(a, src, inp)) @ d["w" + j]).movedim(-1, 1)
                    ok = u <= d["t" + j]
                    backup = torch.where(ok[:, None, None, None], p, aff)
                    extra = time.perf_counter() - start
                    y = norm(a, mods[i], pair[i])
                    values = evaluate(p, y, aff, d["m" + j])
                    values.update(
                        accepted=ok, disagreement=u, fallback=error(backup - y)
                    )
                    assert all(v.isfinite().all() for v in values.values())
                    report["rows"].append(
                        dict(
                            method=k,
                            shard=s,
                            target=mods[i],
                            shift=shifted,
                            wall=wall,
                            extra=extra,
                            **{n: v.tolist() for n, v in values.items()},
                        )
                    )
            print(k, s, flush=True)
            Path("runs/fresh.json").write_text(json.dumps(report))
    Path("runs/" + stage + ".json").write_text(json.dumps(report))


if __name__ == "__main__":
    main(sys.argv[1] == "fresh")
