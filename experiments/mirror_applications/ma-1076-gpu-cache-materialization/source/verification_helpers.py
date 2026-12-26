"""Independent count, rank, loss, latency and gate reductions."""
from collections import Counter
import math

import numpy as np
from scipy.special import log_expit

from cohorts import BASES, OPS, BUDGETS, TRAIN, P, PANELS


def development(d, f):
    idx = {(r["panel"], r["seed"]): r for r in d["records"]}
    assert len(idx) == len(d["records"]) == 4
    assert set(idx) == {(w["name"], s) for w in PANELS for s in P["development"]["worlds_or_seeds"]}
    assert not d["audit_opened"] and set(f["seeds"]).isdisjoint(P["development"]["worlds_or_seeds"])
    for name in BASES:
        grid = TRAIN["base_epochs"] if name != "prior" else [0]
        scores = [(math.fsum(r["methods"][name]["hist"][str(e)]["loss"] for r in idx.values()), e) for e in grid]
        assert min(scores)[1] == f["epochs"][name]
    options = []
    for k in BUDGETS:
        metrics = [r["private"]["rotate." + str(k)]["metrics"]["overall"] for r in idx.values()]
        auc, loss = [math.fsum(row[key] for row in metrics) / len(metrics) for key in ("auc", "loss")]
        assert abs(f["development_by_k"][str(k)]["auc"] - auc) < 1e-12
        assert abs(f["development_by_k"][str(k)]["loss"] - loss) < 1e-12
        options.append((-auc, loss, k))
    assert min(options)[2] == f["k"]


def identify(train, test):
    counts = Counter(train.x.numpy()[:, 1].tolist())
    order = sorted(counts, key=lambda k: (-counts[k], k))
    keys = {k: np.array(sorted(order[:k]), dtype=np.int32) for k in BUDGETS}
    items = test.x.numpy()[:, 1]
    seen = np.array([j in counts for j in items])
    masks = dict(overall=np.ones(len(items), bool), seen=seen, cold=~seen)
    for k, selected in keys.items():
        key_set = set(selected)
        hit = np.array([j in key_set for j in items])
        masks["hit" + str(k)] = hit
        masks["miss" + str(k)] = ~hit
    return keys, masks


def compare(y, pred, masks, recorded):
    assert set(masks) == set(recorded)
    scores = []
    losses = -log_expit((2 * y.astype(float) - 1) * pred.astype(float))
    for part, mask in masks.items():
        row = recorded[part]
        assert mask.sum() == row["n"] and y[mask].sum() == row["positive"]
        if mask.any():
            scores.append(abs(losses[mask].mean() - row["loss"]))
        else:
            assert row["loss"] is None
        pos = pred[mask & (y == 1)]
        neg = np.sort(pred[mask & (y == 0)])
        if len(pos) and len(neg):
            wins2 = np.searchsorted(neg, pos, side="left") + np.searchsorted(neg, pos, side="right")
            scores.append(abs(float(wins2.mean() / (2 * len(neg))) - row["auc"]))
        else:
            assert row["auc"] is None
    assert np.isfinite(scores).all() and max(scores) < 1e-12
    return float(max(scores))


def trace(record, n, masks):
    batch, name = record["batch"], record["name"]
    times = sorted(record["ns"])
    assert len(times) == record["n"] == 192 and min(times) > 0
    assert record["requests"] == batch * 192
    starts = [int(j * ((n - batch) / 191.)) if j < 191 else n - batch for j in range(192)]
    count = 0
    if "." in name:
        key = "hit" + name.split(".")[-1]
        count = sum(masks[key][i:i + batch].sum() for i in starts)
    assert count == record["hot_requests"]
    assert record["table_hits"] == (count if name.startswith("stored.") else 0)
    def quantile(q):
        i, a = divmod(q * 191, 1)
        return ((1 - a) * times[int(i)] + a * times[int(i) + 1]) / 1.e6
    check = dict(qps=record["requests"] * 1.e9 / sum(times), total_ms=sum(times) / 1.e6,
                 p50_ms=quantile(.5), p95_ms=quantile(.95), p99_ms=quantile(.99))
    errors = [abs(record[k] / v - 1.) for k, v in check.items()]
    assert max(errors) < 1e-12
    return max(errors)


def independently_decide(g, t, f, check):
    k = str(f["k"])
    rotation = "stored.rotate." + k
    source = "rotate." + k
    def auc(n):
        return g[n]["metrics"]["overall"]["auc"]
    def loss(n):
        return g[n]["metrics"]["overall"]["loss"]
    def rate(n):
        return t[n]["qps"]
    allowed = [["dhe", "stored.dhe." + k]]
    for op in ("bias", "gain", "replace"):
        allowed.append([op + "." + k, "stored." + op + "." + k])
    for name in ["qr_add", "qr_mul", "tt4", "tt8"]:
        if g[name]["bytes"] <= 1.01 * g[rotation]["bytes"]:
            allowed.append([name])
    winners = sorted(allowed, key=lambda pair: (-max(map(auc, pair)), min(map(loss, pair)), pair[0]))
    best = sorted(winners[0], key=lambda name: (-auc(name), loss(name), name))[0]
    quick = max(winners[0], key=rate)
    row, original = g[rotation], g[source]
    assert best == check["reference"] and quick == check["fastest_reference"]
    assert check["auc_delta"] == auc(rotation) - auc(best)
    assert check["loss_delta"] == loss(rotation) - loss(best)
    assert check["speed_vs_best"] == rate(rotation) / rate(quick)
    assert check["speedup"] == rate(rotation) / rate(source)
    assert check["p99_ratio"] == t[rotation]["p99_ms"] / t[source]["p99_ms"]
    fidelity = (abs(auc(rotation) - auc(source)) <= 1e-4 and abs(loss(rotation) - loss(source)) <= 1e-5
                and row["replay"]["equivalent"])
    convert = dict(storage=row["bytes"] <= original["bytes"] * 2 and row["bytes"] < g["full"]["bytes"],
                   speed=check["speedup"] >= 1.15, p99=check["p99_ratio"] <= 1.1, fidelity=fidelity)
    gates = dict(auc=auc(rotation) >= auc(best) + .003, loss=loss(rotation) <= loss(best) + .001,
                 throughput=check["speed_vs_best"] >= .8)
    assert convert == check["materialized"] and gates == check["views"]
    return all(convert.values()), all(convert.values()) and all(gates.values())
