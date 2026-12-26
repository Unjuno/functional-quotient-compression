"""Descriptive user-cluster uncertainty and Pareto comparisons after the locked decision."""
import argparse
import json
from pathlib import Path

import numpy as np

import events
from inputs import sha
from model import METHODS
import run


def placement(labels, scores, user):
    """Compute pair placements after tie-grouping the sorted logits."""
    labels = np.asarray(labels, dtype=np.bool_)
    order = np.argsort(scores, kind="stable")
    z, y = scores[order], labels[order]
    starts = np.r_[0, np.flatnonzero(z[1:] != z[:-1]) + 1]
    counts = np.diff(np.r_[starts, len(z)])
    pos = np.add.reduceat(y.astype(np.int64), starts)
    neg = counts - pos
    p, n = int(pos.sum()), int(neg.sum())
    if min(p, n) == 0:
        raise ValueError("need both labels")
    positive = (neg.cumsum() - .5 * neg) / n
    negative = (p - pos.cumsum() + .5 * pos) / p
    auc = float((positive * pos).sum() / p)
    assert abs(auc - float((negative * neg).sum() / n)) < 1e-12
    contribution = np.where(y, np.repeat((positive - auc)/p, counts),
                             np.repeat((negative - auc)/n, counts))
    sums = np.bincount(user[order], weights=contribution, minlength=1000)
    assert abs(sums.sum()) < 1e-10
    return auc, sums


def fronts(records):
    def compute(m):
        selected = [r for r in records if r["method"] == m]
        return np.mean([[-r["bytes"], r["metrics"]["is_click"]["auc"],
                        r["metrics"]["is_like"]["auc"], r["latency"]["qps"]]
                       for r in selected], axis=0)
    vectors = {m:compute(m) for m in METHODS}
    def dominating(method, dims):
        a = vectors[method][:dims]
        return [m for m, v in vectors.items() if (v[:dims] >= a).all() and (v[:dims] > a).any()]
    return {mode: {m:dominating(m,dims) for m in METHODS}
            for dims,mode in [(3,"bytes_quality"),(4,"bytes_quality_qps")]}


def summarize(artifacts):
    run.check_freeze()
    data = json.loads(run.AUDIT.read_text())
    assert run.assess(data["records"]) == data["assessment"]
    test = events.encode(events.partition(events.sampled("late"), "audit"))
    user = test.x[:,0].numpy()
    groups = len(np.unique(user))
    table = {}
    for row in data["records"]:
        stem = f"{row['seed']}_{row['method']}"
        logits_file = artifacts / (stem + ".npy")
        assert sha(logits_file) == row["logit_sha256"]
        logits = np.load(logits_file, allow_pickle=False)
        for j, task in enumerate(run.TARGETS):
            auc, scores = placement(test.y[:,j].numpy(), logits[:,j], user)
            assert abs(auc - row["metrics"][task]["auc"]) < 1e-10
            table.setdefault((row["method"],task),[]).append((auc, scores))
    result = {}
    for control in METHODS:
        if control == "mirror":
            continue
        result[control] = {}
        for task in run.TARGETS:
            trial, ref = table["mirror",task], table[control,task]
            delta = float(np.mean([a[0]-b[0] for a,b in zip(trial,ref)]))
            contrib = np.mean([a[1]-b[1] for a,b in zip(trial,ref)], axis=0)
            se = float(np.sqrt(groups/(groups-1) * (contrib**2).sum()))
            result[control][task] = dict(delta=delta, se=se,
                                         normal_95=[delta-1.96*se, delta+1.96*se])
    by_seed = {str(seed):fronts([r for r in data["records"] if r["seed"]==seed])
               for seed in run.P["fresh"]["seeds"]}
    out = dict(audit_sha256=sha(run.AUDIT), independent_decision=False, users=groups,
               mirror_minus_control=result, dominators=dict(by_seed,mean=fronts(data["records"])))
    run.save(run.RUNS/"diagnostics.json", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("/tmp/ma1070-artifacts"))
    summarize(parser.parse_args().artifacts)
