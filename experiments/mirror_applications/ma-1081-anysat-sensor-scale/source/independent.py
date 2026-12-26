"""Second implementation of policy dispatch and the evaluation, using paid files."""

from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from bundle import load
from contract import ALL, LOG, SEEDS, VIEWS, check, read, require_open, sha
from encode import cached, cells
from sampling import truth


def direct(state, policy, source, ratio, features, residual):
    # The loaded arrays are the complete fitted state. No Head, address or ALT calls.
    which = int(source != "s1")
    slope = [0.0, 0.5, 1.0, 1.5][ratio - 1]
    if policy in ("spatial", "fixed"):
        slope = 1.0
    if policy == "swap":
        which = 1 - which
    if policy == "zero":
        slope = 0.0
    if policy == "common":
        which = 0

    def affine(z, i):
        return F.linear(z, state["weight"][i], state["bias"][i])

    if policy == "private":
        return affine(features, 2 * which + (0 if ratio <= 2 else 1))
    if policy == "interpolate":
        left = affine(features, 2 * which)
        right = affine(features, 2 * which + 1)
        return left + slope * (right - left)
    if policy == "native":
        return affine(features, 0)
    if policy == "free":
        extra = F.linear(residual, state["delta"][which], state["offset"][which])
        return affine(features, 0) + slope * extra
    if policy == "rank1":
        rank = F.linear(features, state["u"][which].unsqueeze(0))
        return affine(features, 0) + rank * (state["v"][which] * slope)
    carrier = features if policy == "gate" else residual
    return affine(features + carrier * (slope * state["gain"][which]), 0)


def detail(x):
    # Centered 3x3 mean after clamping the two spatial indices.
    rows = torch.arange(-1, x.shape[1] + 1).clamp(0, x.shape[1] - 1)
    cols = torch.arange(-1, x.shape[2] + 1).clamp(0, x.shape[2] - 1)
    padded = x.index_select(1, rows).index_select(2, cols)
    avg = F.avg_pool2d(padded.permute(0, 3, 1, 2), 3, 1)
    return x - avg.permute(0, 2, 3, 1)


def confusions(labels, pred):
    mats = []
    for y, z in zip(labels, pred, strict=True):
        use = y >= 0
        m = np.zeros((5, 5), np.int64)
        np.add.at(m, (y[use], z[use]), 1)
        mats.append(m)
    return np.stack(mats)


def summarize(cm):
    true_counts = cm.sum(axis=-1)
    pred_counts = cm.sum(axis=-2)
    hit = np.diagonal(cm, axis1=-2, axis2=-1)
    union = true_counts + pred_counts - hit
    iou = np.divide(hit, union, where=union > 0, out=np.zeros_like(hit, dtype=float))
    f1 = np.divide(2 * hit, union + hit, where=union > 0, out=np.zeros_like(hit, dtype=float))
    n = np.count_nonzero(union, axis=-1).clip(1)
    return np.sum(iou, axis=-1) / n, np.sum(f1, axis=-1) / n, iou


def grouped(s, r):
    if s == "spot":
        return "BOTH" if r % 2 == 0 else "SENSOR"
    return "GSD" if r % 2 == 0 else "KNOWN"


def counts_archive():
    require_open()
    row = read(LOG / "SCORE.json")["site_file"]
    f = check(LOG / row["file"], row["sha256"], row["bytes"])
    facts = read(LOG / "DATA_TEST.json")["facts"]
    with np.load(f, allow_pickle=False) as q:
        assert q["methods"].tolist() == VIEWS and q["seeds"].tolist() == SEEDS
        assert list(zip(q["sensor"].tolist(), q["ratio"].tolist(), strict=True)) == cells("test")
        assert q["site"].tolist() == facts["ids"]
        assert q["layout"].item() == "method,seed,cell,site,true,prediction"
        assert q["counts"].shape == (13, 3, 12, 64, 5, 5)
        assert q["counts"].dtype == np.uint16
        return q["counts"].astype(np.int64), q["areas"].astype(np.int64)


@torch.inference_mode()
def replay(rows, cm, geo):
    require_open()
    fits = read(LOG / "FIT.json")["final"]
    records = {(r["sensor"], int(r["ratio"]), int(r["seed"]), r["method"]): r for r in rows}
    target, area = truth("test")
    y = target.numpy()
    info = read(LOG / "DATA_TEST.json")["facts"]
    assert len(records) == len(rows) == 468
    assert np.array_equal(area.numpy(), geo)
    params = {}
    for seed in SEEDS:
        for p in VIEWS:
            state, header = load(fits[str(seed)]["artifacts"][p])
            assert header["policy"] == p
            params[seed, p] = state
    maxdiff = 0.0
    for j, (s, r) in enumerate(cells("test")):
        feats = cached("test", s, r)
        details = [detail(x) for x in feats.split(4)]
        for u, seed in enumerate(SEEDS):
            for v, tag in enumerate(VIEWS):
                rec = records[s, r, seed, tag]
                assert rec["group"] == grouped(s, r)
                zz = []
                for x, dx in zip(feats.split(4), details, strict=True):
                    logits = direct(params[seed, tag], tag, s, r, x, dx)
                    assert torch.isfinite(logits).all()
                    zz.append(logits.argmax(-1).to(torch.uint8))
                pred = torch.cat(zz).numpy()
                assert rec["prediction_sha256"] == sha(pred.tobytes())
                fresh = confusions(y, pred)
                assert np.array_equal(cm[v, u, j], fresh)
                current = fresh.sum(0)
                assert current.sum() == int(rec["valid_pixels"]) == sum(info["class_counts"])
                assert current.sum(1).tolist() == info["class_counts"]
                m, f, per = summarize(current)
                obs = [m, f, *per, *[summarize(fresh[geo == i].sum(0))[0] for i in [0, 1]]]
                ref = [
                    float(rec[k])
                    for k in ["miou", "macro_f1", *[f"iou_{i}" for i in range(5)], *info["areas"]]
                ]
                maxdiff = max(maxdiff, float(np.max(np.abs(np.array(obs) - ref))))
        del feats, details
        print("replay", s, r, "39 hashes and 2496 confusion matrices", flush=True)
    assert maxdiff <= 1e-13
    return {
        "rows": len(records),
        "site_confusions": int(np.prod(cm.shape[:-2])),
        "checked": True,
        "max_difference": maxdiff,
        "prediction_hashes": len(records),
    }


def intervals(cm, geo, reference):
    # Select sites inside each stratum directly, independently of the count-matrix method.
    assert np.bincount(geo).tolist() == [32, 32]
    rng = np.random.Generator(np.random.PCG64(1081030))
    samples = np.hstack(
        [np.where(geo == i)[0][rng.integers(32, size=(2000, 32))] for i in range(2)]
    )
    by_group = defaultdict(list)
    for j, pr in enumerate(cells("test")):
        by_group[grouped(*pr)].append(j)
    err = []
    for g, index in by_group.items():
        base = reference[g]
        dist = {}
        for i, name in enumerate(VIEWS):
            paired = cm[i][:, index]
            m, f, _ = summarize(paired.sum(axis=2))
            err.extend(abs(m.mean(-1) - base["by_seed"][name]))
            err.extend(
                [abs(m.mean() - base["scores"][name]), abs(f.mean() - base["macro_f1"][name])]
            )
            # Each tile supplies 32 sampled sites in each draw, across all seeds/ratios.
            result = []
            for block in np.array_split(samples, 25):
                obs = np.take(paired, block, axis=2).sum(axis=3)
                result.extend(summarize(obs)[0].mean(axis=(0, 1)))
            dist[name] = np.asarray(result)
        for name, item in base["view_minus"].items():
            actual = np.percentile(dist["view"] - dist[name], [2.5, 97.5])
            err.extend(abs(actual - item["ci"]))
            err.append(abs(base["scores"]["view"] - base["scores"][name] - item["delta"]))
    assert max(err) < 1e-12
    return {"paired_intervals": 48, "draws": 2000, "max_error": float(max(err))}


def times(doc):
    assert doc["batch"] == 4 and doc["seed"] == SEEDS[0] and set(doc["sensors"]) == set(ALL)
    order = np.random.default_rng(1081040)
    total = 0
    for s in ALL:
        record = doc["sensors"][s]
        assert record["order"] == order.permutation(VIEWS).tolist()
        assert record["frozen"] == read(LOG / "OPENED.json")
        for kind, n in [(record["full"], 9), (record["head"]["2"], 61), (record["head"]["4"], 61)]:
            assert set(kind) == set(VIEWS + ["encoder"] if n == 9 else VIEWS)
            for b in kind.values():
                t = sorted(b["ns"])
                assert len(t) == n and t[0] > 0
                k = 0.95 * (n - 1)
                lo = int(k)
                p = t[lo] + (k - lo) * (t[min(n - 1, lo + 1)] - t[lo])
                assert abs(t[n // 2] / 1e6 - b["ms"]) < 1e-8
                assert abs(p / 1e6 - b["p95"]) < 1e-8
                assert abs(4e9 / t[n // 2] - b["images_s"]) < 1e-8
                total += len(t)
    assert total == 5136
    return {
        "warmed_windows": total,
        "full": 378,
        "heads": 4758,
        "recomputed_medians_p95_and_rates": True,
    }
