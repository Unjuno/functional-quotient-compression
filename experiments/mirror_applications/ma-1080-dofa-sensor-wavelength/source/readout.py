"""Coverage-weighted decoder. Full-resolution confusion without upsampling labels."""

from hashlib import sha256
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F

from settings import DEST, RUN, P, SENSORS, LOCK, MARK, NAMES, dump, get, versions, write, setup
from features80 import head_key, inputs, loaded


def choose_indices(n, seed):
    return np.random.default_rng(seed).choice(n, size=int(n * 0.85), replace=False)


def fit(x, y, alpha, seed, independent):
    start = perf_counter()
    ix = choose_indices(len(y), seed)
    targets = y[ix].flatten(0, 1).double()
    state = {}
    for name in list(x) if independent else ["shared"]:
        feature = [x[name]] if independent else list(x.values())
        a = torch.cat([t[ix].flatten(0, 1) for t in feature]).double()
        b = targets.repeat(len(feature), 1)
        w = b.sum(1, keepdim=True) / 2304.0
        b = b / b.sum(1, keepdim=True).clamp_min(1.0)
        sx, sy = [(z * w).sum(0) / w.sum() for z in [a, b]]
        a, b = a - sx, b - sy
        h = (a * w).T
        gram = h @ a
        gram.diagonal().add_(w.sum() * alpha)
        beta = torch.linalg.solve(gram, h @ b)
        state[name + ".w"] = beta.T.float()
        state[name + ".b"] = (sy - sx @ beta).float()
    return state, dict(
        fit_s=perf_counter() - start,
        tiles=len(ix),
        images=2 * len(ix),
        valid_tokens=int((targets.sum(1) > 0).sum()) * 2,
        indices_sha256=sha256(ix.astype("<i8").tobytes()).hexdigest(),
        alpha=alpha,
        seed=seed,
        closed_form_systems=2 if independent else 1,
    )


def logits(features, head, sensor):
    k = "shared" if "shared.w" in head else sensor
    return F.linear(features, head[k + ".w"], head[k + ".b"])


def miou(cm):
    c = np.asarray(cm)
    tp = np.diagonal(c, axis1=-2, axis2=-1)
    union = c.sum(-1) + c.sum(-2) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp, dtype=float), where=union > 0)
    return iou.sum(-1) / np.maximum(1, (union > 0).sum(-1))


def confusion(pred, y, scene):
    ids = F.one_hot(pred, 7)
    # Sum ground-truth pixel counts for each predicted token class.
    per_tile = y.transpose(1, 2) @ ids
    majority = F.one_hot(y.argmax(-1), 7) * (y.sum(-1) > 0).unsqueeze(-1)
    token_tile = majority.transpose(1, 2) @ ids
    out = torch.zeros(int(scene.max()) + 1, 7, 7, dtype=torch.long)
    out.index_add_(0, scene, per_tile)
    return out.numpy(), token_tile.sum(0).numpy()


def score(x, y, scene, head, sensor):
    value = logits(x, head, sensor)
    pred = value.argmax(-1)
    cms, token_cm = confusion(pred, y, scene)
    cm = cms.sum(0)
    return dict(
        miou=float(miou(cm)),
        token_miou=float(miou(token_cm)),
        pixel_acc=float(np.trace(cm) / cm.sum()),
        scenes=cms.tolist(),
        majority_confusion=token_cm.tolist(),
        pred_sha256=sha256(pred.byte().numpy().tobytes()).hexdigest(),
    )


def score_dev(x, labels, head):
    return {k: score(z, labels["y"], labels["scene"], head, k)["miou"] for k, z in x.items()}


def choose(train, dev, counts, dest):
    xtrain, xdev = [inputs(dest, obj, "native") for obj in [train, dev]]
    grid = []
    for alpha in [0.001, 0.01, 0.1]:
        rows = []
        for seed in P["development"]["worlds_or_seeds"]:
            head, info = fit(xtrain, counts["train"]["y"], alpha, seed, False)
            rows.append(dict(**info, metrics=score_dev(xdev, counts["dev"], head)))
        grid.append(
            dict(
                alpha=alpha,
                mean=float(np.mean([a for r in rows for a in r["metrics"].values()])),
                rows=rows,
            )
        )
    return max(grid, key=lambda r: (r["mean"], r["alpha"]))["alpha"], grid


@torch.inference_mode()
def prepare_heads(raw, dest=DEST, store=True):
    t = perf_counter()
    panels = raw["panels"]
    counts = {k: loaded(dest, v["counts"]) for k, v in panels.items()}
    alpha, grid = choose(panels["train"], panels["dev"], counts, dest)
    print("dev grid", [(r["alpha"], r["mean"]) for r in grid], flush=True)
    seeds = P["fresh"]["worlds_or_seeds"]
    heads, dev = {}, {}
    for tag in NAMES:
        key = head_key(tag)
        if key != tag:
            heads[tag] = heads[key]
        else:
            x = inputs(dest, panels["train"], tag)
            heads[tag] = {}
            for seed in seeds:
                head, info = fit(x, counts["train"]["y"], alpha, seed, tag == "independent")
                row = dump(
                    dest / f"{tag}-{seed}.st",
                    head,
                    outputs=7,
                    head="per_sensor" if tag == "independent" else "shared",
                    affine=True,
                )
                heads[tag][str(seed)] = {**row, **info}
        x = inputs(dest, panels["dev"], tag)
        dev[tag] = [score_dev(x, counts["dev"], loaded(dest, row)) for row in heads[tag].values()]
        print(tag, np.round([np.mean([z[s] for z in dev[tag]]) for s in SENSORS], 5), flush=True)
    result = dict(
        experiment_id=P["experiment_id"],
        **raw,
        heads=heads,
        alpha=alpha,
        grid=grid,
        dev_fit_spectrum=dev,
        prep_head_s=perf_counter() - t,
        environment=versions(),
    )
    if store:
        write(RUN / "DEVELOPMENT.json", result)
    return result


if __name__ == "__main__":
    setup()
    if MARK.exists() or LOCK.exists():
        raise RuntimeError("development closed")
    prepare_heads(get(DEST / "preparation.json"))
