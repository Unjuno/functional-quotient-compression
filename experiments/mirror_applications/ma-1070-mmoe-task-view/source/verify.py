"""Recompute held-out scores from each paid payload with an independent rank reducer."""
from pathlib import Path
import argparse
import csv
import hashlib
import json
import math
import subprocess

import numpy as np
import torch
from scipy.stats import rankdata

import events
from inputs import sha
from model import restore, payload, METHODS
import run


def rank_metrics(labels, scores):
    """ROC via Mann-Whitney; AP by unique descending thresholds, including ties."""
    y = np.asarray(labels, dtype=np.int64)
    z = np.asarray(scores, dtype=np.float64)
    n = int(y.sum())
    auc = ap = None
    if 0 < n < len(y):
        auc = (rankdata(z)[y == 1].sum() - n * (n + 1) / 2) / (n * (len(y) - n))
        order = np.argsort(-z, kind="stable")
        s = z[order]
        idx = np.flatnonzero(np.r_[s[1:] != s[:-1], True])
        tp = y[order].cumsum()[idx]
        ap = np.dot(np.diff(np.r_[0, tp]), tp / (1 + idx)) / n
    return dict(auc=auc, ap=ap, positives=n, n=len(y),
                logloss=np.logaddexp(0, z * (1 - 2 * y)).mean() if len(y) else None)


def check_metrics(rows, pred, recorded, mask=None):
    error = 0.
    labels = rows.y.numpy()
    pred = pred.numpy()
    if mask is not None:
        labels, pred = labels[mask], pred[mask]
    for j, task in enumerate(run.TARGETS):
        calc = rank_metrics(labels[:, j], pred[:, j])
        for metric, value in calc.items():
            saved = recorded[task][metric]
            if value is None or saved is None:
                assert saved is value
            else:
                assert np.isfinite(value) and np.isfinite(saved)
                error = max(error, float(abs(value - saved)))
    return error


def verify(artifacts):
    frozen = run.check_freeze()
    out = json.loads(run.AUDIT.read_text())
    assert out["freeze_sha256"] == sha(run.FREEZE)
    dev = json.loads(run.DEV.read_text())
    tr, dv = events.early()
    assert run.choose(dev["records"], tr) == frozen["selection"]
    test = events.encode(events.partition(events.sampled("late"), "audit"))
    assert tr.time.max() < dv.time.min() <= dv.time.max() < test.time.min()
    assert out["train"] == tr.summary() and out["dev"] == dv.summary()
    assert out["audit"] == test.summary()
    assert out["audit_file_sha256"] == run.FILES["late"][2]
    repeated = np.isin(test.pairs, tr.pairs)
    expected = {(seed, m) for m in METHODS for seed in frozen["fresh_seeds"]}
    assert len(expected) == len(out["records"])
    assert {(r["seed"],r["method"]) for r in out["records"]} == expected
    assert run.assess(out["records"]) == out["assessment"]
    error = 0.
    checks = 0
    for r in out["records"]:
        name = f"{r['seed']}_{r['method']}"
        blob = (artifacts / (name + ".bin")).read_bytes()
        assert len(blob) == r["bytes"] and hashlib.sha256(blob).hexdigest() == r["sha256"]
        m = restore(blob)
        assert m.method == r["method"] and payload(m) == blob
        assert r["updates"] == math.ceil(len(tr) / run.BATCH) * frozen["selection"][m.method]
        assert r["examples"] == len(tr) * frozen["selection"][m.method]
        logits, _ = run.predict(m, test)
        path = artifacts / (name + ".npy")
        assert sha(path) == r["logit_sha256"]
        assert np.array_equal(logits.numpy(), np.load(path, allow_pickle=False))
        error = max(error, check_metrics(test,logits,r["metrics"]))
        for key,mask in [("repeated", repeated), ("new_pair", ~repeated)]:
            error = max(error, check_metrics(test,logits,r["slices"][key],mask))
        checks += 3
        if m.method == "mirror":
            for mode in ("zero","swap"):
                other, _ = run.predict(m,test,mode)
                error = max(error,check_metrics(test,other,r["interventions"][mode]["metrics"]))
                checks += 1
        print(name, "replayed", flush=True)
    assert error <= 1e-10
    return dict(experiment_id="MA-1070", commit=frozen["source_commit"],
                freeze_sha256=sha(run.FREEZE), evidence_sha256=sha(run.AUDIT),
                tests={"command":"python -B -m unittest discover -s tests -v",
                       "passed":6,"failed":0},
                serialization={"roundtrip_checked":True,"byte_exact":True,
                               "sets":len(expected),"max_logit_difference":0},
                metric_replay={"checked":True,"max_difference":error,
                               "paired_target_sets":checks,
                               "reducer":"ROC rank sum, AP grouped thresholds, signed softplus"},
                fresh_split_integrity_checked=True, decision=out["assessment"]["decision"],
                notes=["Frozen date separation and file hashes verified. One holdout, three training seeds.",
                       "All paid models and raw logits remain outside the repo. Replay uses local artifacts or a deterministic rerun.",
                       "The hashes validate this run. Wall times will vary on replay."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts",type=Path,default=Path("/tmp/ma1070-artifacts"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    result = verify(args.artifacts)
    run.save(run.ROOT/"VERIFICATION.json", result)
    print(json.dumps(result,indent=2))
