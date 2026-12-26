"""Read the recreated deployment files. Verify identities, paired decisions and timing reductions."""
import argparse
import hashlib
import json
import math
import sys
import unittest

import numpy as np
import torch

from cohorts import ROOT, P, CACHE, AUDIT, TIMES, DEV, CHOICE, PANELS, init, sha, save
from cohorts import frozen, hashes, git, prepare, dataset, rules
from serving import NAMES, restore, dump, Stored
from verification_helpers import development, compare, identify, trace, independently_decide
from cache_report import check as check_csv


@torch.inference_mode()
def replay():
    init()
    f = frozen()
    rules()
    prepare(audit=True)
    raw, dev, timing = [json.loads(p.read_text()) for p in [AUDIT, DEV, TIMES]]
    development(dev, f)
    assert f["hashes"] == hashes() == dev["files"]
    assert all(f[k] == v for k, v in dev["selection"].items())
    assert raw["freeze_sha256"] == sha(CHOICE) and raw["latencies_sha256"] == sha(TIMES)
    assert git("rev-parse", f["source_commit"] + ":./runs/development.json") == git(
        "hash-object", "runs/development.json")
    assert raw["environment"]["threads"] == 1 and len(raw["records"]) == 204
    assert len(timing["records"]) == 612
    assessment = raw["assessment"]
    assert len(assessment["checks"]) == 6
    n, conversions, pairs, qerr, terr, logerr, nd = 0, 0, [], 0., 0., 0., 0
    for w in PANELS:
        p = w["name"]
        train, sample, paid_keys, meta = dataset(w, audit=True)
        assert meta == raw["parts"][p]
        assert all(d["parts"] == {k: meta[k] for k in ("train", "dev")}
                   for d in dev["records"] if d["panel"] == p)
        keys, masks = identify(train, sample)
        assert all(np.array_equal(keys[k], x.numpy()) for k, x in paid_keys.items())
        for s in f["seeds"]:
            folder = CACHE / "recreated" / f"{p}_{s}"
            def match(r):
                return (r["panel"], r["seed"]) == (p, s)
            g = {r["name"]: r for r in raw["records"] if match(r)}
            assert set(g) == set(NAMES)
            assert json.loads((folder / "check.json").read_text()) == dict(
                panel=p, seed=s, audit_sha256=sha(AUDIT), models={k: v["sha256"] for k, v in g.items()})
            original = CACHE / "paid" / f"{p}_{s}"
            scores = {}
            for name in NAMES:
                row = g[name]
                path = folder / (name + ".bin")
                assert sha(path) == row["sha256"] and path.stat().st_size == row["bytes"]
                if (original / path.name).is_file():
                    assert (original / path.name).read_bytes() == path.read_bytes()
                m = restore(path.read_bytes())
                assert dump(m) == path.read_bytes()
                assert sum(v.numpy().nbytes for v in m.state_dict().values()) == row["resident"]
                if "." in name:
                    k = int(name.split(".")[-1])
                    assert np.array_equal(m.keys.numpy(), keys[k])
                z = torch.cat([m(t) for t in sample.x.split(4096)]).numpy()
                scores[name] = z
                assert np.isfinite(z).all()
                assert hashlib.sha256(z.astype("<f4").tobytes()).hexdigest() == row["logit_sha256"]
                qerr = max(qerr, compare(sample.y.numpy(), z, masks, row["metrics"]))
                if name.startswith("stored."):
                    conversions += 1
                    _, op, size = name.split(".")
                    assert isinstance(m, Stored) and not hasattr(m, "code")
                    source = "dhe" if op == "dhe" else op + "." + size
                    assert row["source"] == source
                    mask = masks["miss" + size]
                    err = float(np.max(np.abs(z - scores[source])))
                    miss = float(np.max(np.abs(z[mask] - scores["dhe"][mask])))
                    logerr = max(logerr, err, miss)
                    assert row["replay"] == dict(max_logit_difference=err, max_miss_difference=miss,
                                                 equivalent=max(err, miss) <= 2e-5)
                    assert row["hits"] == int((~mask).sum())
                    d = len(z) + int(mask.sum())
                    assert d == row["compute"]["decoder_rows"]
                    assert math.isclose(16 + d * 8448 / len(z), row["compute"]["macs"])
                    assert row["conversion_s"] > 0
                    assert (m.bias is None) == (op != "bias")
                    if op in ("gain", "rotate", "replace"):
                        assert row["bytes"] == g["stored.dhe." + size]["bytes"]
                else:
                    assert row["hits"] == 0 and row["source"] is None
                    info = row["fit"]
                    ep = f["epochs"][name] if name in f["epochs"] else P["training"]["private_epochs"]
                    assert ep == info["epochs"]
                    train_n = int(np.isin(train.x[:, 1].numpy(), keys[k]).sum()) if "." in name else len(train)
                    b = P["training"]["batch"]
                    assert info["examples"] == train_n * max(ep, 1)
                    assert info["updates"] == ep * (train_n // b + (train_n % b > 1))
                n += 1
                nd += len(masks)
            for b in (1, 64, 512):
                t = {r["name"]: r for r in timing["records"] if match(r) and r["batch"] == b}
                assert set(t) == set(NAMES)
                for row in t.values():
                    terr = max(terr, trace(row, len(sample), masks))
            record, = [r for r in assessment["checks"] if match(r)]
            pairs.append(independently_decide(g, t, f, record))
            print(p, s, "replayed", len(g), flush=True)
    assert n == 204 and conversions == 90 and logerr <= 2e-5
    assert sum(x for x, _ in pairs) == assessment["passes_conversion"]
    assert sum(y for _, y in pairs) == assessment["passes_joint"]
    assert ("PROMISING" if all(y for _, y in pairs) else "FAIL") == assessment["cpu"]
    check_csv()
    test = unittest.TextTestRunner(stream=sys.stdout).run(unittest.defaultTestLoader.discover(str(ROOT / "tests")))
    assert test.wasSuccessful() and not test.skipped and test.testsRun >= 7
    return dict(experiment_id=P["experiment_id"], decision="NOT ESTABLISHED",
                commit=git("log", "-1", "--format=%H", "--", "FREEZE.json"),
                cpu_decision=assessment["cpu"], cpu_conversion_passes=assessment["passes_conversion"],
                cpu_joint_passes=assessment["passes_joint"], gpu_counters_measured=False,
                tests=dict(command="python -B -m unittest discover -s tests -v", passed=test.testsRun, failed=0),
                serialization=dict(roundtrip_checked=True, byte_exact=True, recreated_files=n,
                                   materializations=conversions, inference_hashes_matched=n),
                metric_replay=dict(checked=True, subsets=nd, max_difference=qerr, trace_reductions=612,
                                   max_relative_timing_error=terr, rechecked_windows=612 * 192,
                                   maximum_source_to_cache_logit_error=logerr),
                fresh_split_integrity_checked=True, dev_selection_replayed=True, cpu_gates_rechecked=True,
                hashes={key: sha(ROOT / key) for key in ("FREEZE.json", "runs/audit.json", "runs/latencies.json",
                        "runs/paired.csv", "RESULTS_CORE.csv", "runs/frontiers.json", "runs/summary.csv")},
                notes=["CPU-only storage, quality and timing. GPU claim remains open.",
                       "Each direct and materialized file is byte-identical to its own reconstruction.",
                       "Changing GEMM grouping can yield small differences between forms."])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    record = replay()
    if args.write:
        save(ROOT / "VERIFICATION.json", record)
    else:
        assert record == json.loads((ROOT / "VERIFICATION.json").read_text())
    print(json.dumps(record, indent=2))
