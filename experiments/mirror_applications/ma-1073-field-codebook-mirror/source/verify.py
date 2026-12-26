"""Check saved fits, independent metrics, decisions and machine-readable report."""
import argparse
import hashlib
import json
import subprocess
import sys
import unittest

import numpy as np
import torch

from panels import AUDIT, CACHE, DEV, FREEZE, NAMES, P, PANELS, ROOT
from panels import dataset, frozen, git, hashes, init, prepare, save, sha, windows
from tables import decode, encode
from crosscheck import check_address, check_gates, check_intervals, check_selection
from crosscheck import differences, errors, prepare_masks


@torch.inference_mode()
def predictions(m, x, field=None):
    return torch.cat([m(t, field) for t in torch.split(x, 4096)]).numpy()


def verify(rebuilt=True):
    init()
    f = frozen()
    windows()
    a = json.loads(AUDIT.read_text())
    dev = json.loads(DEV.read_text())
    assert f["files"] == dev["files"] == hashes() and a["freeze_sha256"] == sha(FREEZE)
    assert a["experiment_id"] == f["experiment_id"] == dev["experiment_id"] == "MA-1073"
    check_selection(dev, f)
    decision = check_gates(a["records"], f, a["assessment"])
    freeze_commit = git("log", "-1", "--format=%H", "--", "FREEZE.json")
    subprocess.run(["git", "merge-base", "--is-ancestor", f["source_commit"], freeze_commit],
                   check=True, cwd=ROOT)
    assert git("rev-parse", f["source_commit"] + ":./runs/development.json") == git(
        "hash-object", "runs/development.json")
    assert a["environment"]["threads"] == f["environment"]["threads"] == 1
    choice = f["selection"]
    rerun = CACHE / "reconstructed" if rebuilt else CACHE / "paid"
    prepare(audit=True)
    n, worst, max_fold, ci_error = 0, 0., 0., 0.
    assert len(a["folded"]) == len(PANELS) * len(f["seeds"])
    for w in PANELS:
        panel = w["name"]
        train, test, parts = dataset(w, "audit")
        assert parts == a["parts"][panel]
        assert dev["parts"][panel] == {k: v for k, v in parts.items() if k != "audit"}
        keys, masks, same = prepare_masks(train, test)
        table = {k: [] for k in [choice, choice.replace(".rotate", ".block"),
                                  choice.replace(".rotate", ".plain"), "qr_add", "full"]}
        for seed in f["seeds"]:
            folder = rerun / f"{panel}_{seed}"
            rows = {r["name"]: r for r in a["records"] + a["folded"]
                    if (r["panel"], r["seed"]) == (panel, seed)}
            assert set(rows) == {*NAMES, "folded"}
            if rebuilt:
                proof = json.loads((folder / "rebuild.json").read_text())
                assert proof == dict(panel=panel, seed=seed, audit_sha256=sha(AUDIT),
                                    models={k: r["sha256"] for k, r in rows.items()})
            for name in (*NAMES, "folded"):
                r = rows[name]
                p = folder / (name + ".bin")
                assert p.stat().st_size == r["bytes"] and sha(p) == r["sha256"]
                m = decode(p.read_bytes())
                assert m.name == (choice.replace(".rotate", ".block") if name == "folded" else name)
                assert all(np.array_equal(k.numpy(), expected) for k, expected in zip(m.keys(), keys)
                           if k is not None)
                assert encode(m) == p.read_bytes()
                m.refresh()
                assert encode(m) == p.read_bytes()
                check_address(m, r["address"], keys)
                if name != "folded":
                    assert r["epochs"] == f["epochs"][name]
                    assert r["examples"] == max(r["epochs"], 1) * len(train)
                    batch = P["training"]["batch"]
                    assert r["updates"] == (len(train) // batch + (len(train) % batch > 1)) * r["epochs"]
                    assert r["train_s"] > 0
                timing = r["time"]
                assert timing["batch"] == 512 and timing["repeats"] == 48
                assert 0 < timing["p50_ms"] <= timing["p95_ms"] and timing["qps"] > 0
                preds = [predictions(m, test.x, field) for field in [None, 0, 1]]
                z = preds[0]
                assert np.isfinite(preds).all()
                assert hashlib.sha256(z.astype("<f4").tobytes()).hexdigest() == r["logit_sha256"]
                mask = same if m.name.startswith("alias.") else np.zeros_like(same)
                err = differences(r["metrics"], test.y.numpy(), preds, masks, mask)
                worst = max(worst, err)
                if name in table:
                    table[name].append(errors(test.y.numpy(), z))
                if name == choice:
                    base = z
                    expected_fold = encode(m.fold())
                if name == "folded":
                    assert p.read_bytes() == expected_fold and r["source"] == choice
                    delta = float(np.abs(base - z).max())
                    assert r["max_logit_delta"] == delta and r["within_tolerance"] and delta <= 1e-5
                    max_fold = max(max_fold, delta)
                n += 1
            print("replayed", panel, seed, len(rows), flush=True)
        ci_error = max(ci_error, check_intervals(test.x.numpy()[:, 0], table, choice, a["bootstrap"][panel]))
    command = [sys.executable, "-B", "source/field_report.py", "--check"]
    subprocess.run(command, check=True, cwd=ROOT)
    results = unittest.TextTestRunner(stream=sys.stdout).run(unittest.defaultTestLoader.discover(str(ROOT/"tests")))
    assert results.testsRun >= 8 and results.wasSuccessful() and not results.skipped
    return dict(experiment_id=P["experiment_id"], commit=freeze_commit, decision=decision,
                selected=choice, freeze_sha256=sha(FREEZE), audit_sha256=sha(AUDIT),
                tests=dict(command="python -B -m unittest discover -s tests -v", passed=results.testsRun, failed=0),
                serialization=dict(roundtrip_checked=True, byte_exact=True, files=n, logit_sha256_matches=n,
                                   retrained_and_matched=len(a["records"]) if rebuilt else None,
                                   folded_files=len(a["folded"]), folding_max_logit_difference=max_fold),
                metric_replay=dict(checked=True, max_difference=worst, subsets=n * len(P["metrics"]["slices"]),
                                   user_cluster_intervals=8, bootstrap_max_difference=ci_error,
                                   replacement_deltas=n * 4, independent_gate_reduction=True),
                fresh_split_integrity_checked=True, selection_replayed=True, tables_rebuilt=True,
                artifacts={name:sha(ROOT / name) for name in
                           ["RESULTS_CORE.csv", "runs/summary.csv", "runs/frontiers.json"]},
                notes=["Commit is the pre-audit freeze. Timings are measurements from the original CPU run.",
                       "Subset scoring uses an independent tie counter, log-expit and replacement deltas.",
                       "Reconstruction includes all learned fits, empirical priors and deterministic folds."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--originals", action="store_true")
    args = parser.parse_args()
    record = verify(not args.originals)
    if args.write:
        assert not args.originals
        save(ROOT / "VERIFICATION.json", record)
    elif not args.originals:
        assert record == json.loads((ROOT / "VERIFICATION.json").read_text())
    print(json.dumps(record, indent=2))
