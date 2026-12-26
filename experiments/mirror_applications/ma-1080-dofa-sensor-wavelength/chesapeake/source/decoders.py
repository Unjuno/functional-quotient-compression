"""Hold classifier exposure fixed at one image per paired place in the two half designs."""

from hashlib import sha256
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F

from study import (
    WORK,
    LOG,
    SENSORS,
    NAMES,
    SEEDS,
    SPEC,
    FREEZE,
    OPEN,
    MODELS,
    setup,
    dump,
    get,
    write,
    versions,
)
from features80 import loaded
from readout import choose_indices
from physical import feature_id, physical, POLICY

REDIRECT = dict(
    by_role="private",
    mean="private",
    compiled="shared",
    inverse_fixed="rotate",
    constant_fixed="rotate",
    zero_fixed="rotate",
)


def choose(n, seed):
    ids = choose_indices(n, seed)
    assignments = np.random.default_rng(seed + 10000).permutation(len(ids)) % 2
    return torch.from_numpy(ids), torch.from_numpy(assignments)


def design(features, y, seed, tag):
    ids, assign = choose(len(y), seed)
    x = torch.stack([features[k][ids] for k in SENSORS], dim=1)
    labels = y[ids]
    if tag == "private":
        rows = {k: (x[:, i], labels) for i, k in enumerate(SENSORS)}
    elif tag in ("half_mix", "half_flip"):
        take = (1 - assign) if tag == "half_flip" else assign
        rows = {"shared": (x[torch.arange(len(ids)), take], labels)}
    else:
        rows = {"shared": (x.flatten(0, 1), labels.repeat_interleave(2, dim=0))}
    return rows, dict(
        seed=seed,
        paired_sites=len(ids),
        selection=sha256(ids.numpy().tobytes()).hexdigest(),
        assignments=sha256(assign.numpy().tobytes()).hexdigest(),
        half_L=int((assign == 0).sum()),
        half_S=int((assign == 1).sum()),
    )


def solve(x, y):
    x = x.flatten(0, 1).double()
    y = y.flatten(0, 1).double()
    weight = y.sum(1, keepdim=True) / 2304.0
    goal = y / y.sum(1, keepdim=True).clamp_min(1.0)
    mx, my = [(a * weight).sum(0) / weight.sum() for a in [x, goal]]
    center = x - mx
    a = (center * weight).T
    gram = a @ center
    gram.diagonal().add_(0.001 * weight.sum())
    beta = torch.linalg.solve(gram, a @ (goal - my))
    return beta.T.float(), (my - mx @ beta).float()


def fit(features, y, seed, tag):
    start = perf_counter()
    rows, design_info = design(features, y, seed, tag)
    state = {}
    images, valid = {}, {}
    for k, (x, b) in rows.items():
        state[k + ".w"], state[k + ".b"] = solve(x, b)
        images[k], valid[k] = len(b), int((b.sum(-1) > 0).sum())
    return state, dict(**design_info, seconds=perf_counter() - start, images=images, valid_tokens=valid)


def dispatch(tag):
    if tag == "by_role":
        return {"fit": {"L": ["L"], "S": ["S"]}, "test": {"L": ["S"], "S": ["L"]}}
    if tag == "private":
        return {ctx: {"L": ["L"], "S": ["S"]} for ctx in ["fit", "test"]}
    keys = ["L", "S"] if tag == "mean" else ["shared"]
    return {ctx: {s: keys for s in SENSORS} for ctx in ["fit", "test"]}


def save_head(path, state, tag):
    routes = dispatch(tag)
    return dump(path, state, policy=POLICY[tag], routes=routes, reduction="mean", classes=7)


def predict(features, head, sensor, ctx):
    state, metadata = head
    keys = metadata["routes"][ctx][sensor]
    out = [F.linear(features, state[k + ".w"], state[k + ".b"]) for k in keys]
    return out[0] if len(out) == 1 else (out[0] + out[1]) * 0.5


@torch.inference_mode()
def heads(prep, dest=WORK, cache=WORK):
    start = perf_counter()
    ev = prep["training"]
    y = loaded(cache, ev["truth"])["y"]
    store, log, reuse = {}, {}, {}
    for tag in NAMES:
        if tag in REDIRECT:
            reuse[tag] = reuse[REDIRECT[tag]]
        else:
            features = {s: loaded(cache, ev["features"][s][feature_id(tag, s)])["x"] for s in SENSORS}
            reuse[tag] = {}
            log[tag] = {}
            for seed in SEEDS:
                params, info = fit(features, y, seed, tag)
                log[tag][str(seed)] = info
                reuse[tag][str(seed)] = params
        store[tag] = {s: save_head(dest / f"{tag}-{s}.st", h, tag) for s, h in reuse[tag].items()}
        print(tag, store[tag][str(SEEDS[0])]["bytes"], flush=True)
    return dict(
        experiment_id=SPEC["experiment_id"],
        amendment=SPEC["amendment"],
        **prep,
        heads=store,
        fit=log,
        fit_wall_s=perf_counter() - start,
        alpha=0.001,
        environment=versions(),
        generators={k: MODELS["gens"][physical(k)] for k in NAMES},
    )


if __name__ == "__main__":
    setup()
    if FREEZE.exists() or OPEN.exists():
        raise RuntimeError("preparation closed")
    write(LOG / "FIT.json", heads(get(WORK / "training.json")))
