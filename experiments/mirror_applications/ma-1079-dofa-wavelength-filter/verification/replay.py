"""Recreate deployment files and re-score. The opened test may be replayed, never tuned."""
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix, recall_score

from common import (P, ROOT, WORK, RUNS, METHODS, read, check, dump, get, write, digest, setup,
                    wavelengths, frozen, allow_audit, git)
from native import build
from factors import Calibrator, compile_catalog, relative
from model import load_trunk, Generator, features
from probe import export_heads, scores
from spatial import panels, pixels, standardize
from gates import decision, bootstrap


def exact(new, old):
    assert all(new[k] == old[k] for k in ("file", "sha256", "bytes")), (new, old)


def verified(base, row):
    p = check(base / row["file"], row["sha256"])
    assert p.stat().st_size == row["bytes"]
    return p


def rebuild(base, audit, dev):
    fresh = build(base)
    exact(fresh["trunk"], audit["trunk"])
    exact(fresh["generator"], audit["generators"]["native"])
    for key in ("train", "val"):
        exact(fresh["features"][key], dev["features"][key])
    rank, alpha = audit["chosen"]["rank"], audit["chosen"]["alpha"]
    cal = Calibrator(base / "native.st")
    compressed, _ = cal.export(base, rank)
    compiled, _ = compile_catalog(base, cal.native, {p: wavelengths(p) for p in "AB"})
    for name, row in {**compressed, "compiled": compiled}.items():
        exact(row, audit["generators"][name])
    heads = export_heads(dev, alpha, base)
    for seed, row in heads.items():
        exact(row, audit["heads"][seed])
    print("Rebuilt common trunk, generators, heads, and training/validation features", flush=True)
    return fresh


def measure(s, y, ref, row):
    # Independent scoring path uses NumPy and sklearn.
    labels = list(range(10))
    pred = s.argmax(1)
    cm = confusion_matrix(y, pred, labels=labels)
    assert np.array_equal(cm, row["confusion"])
    target = np.eye(10)[y]
    facts = {"accuracy": (pred == y).mean(), "agreement": (pred == ref.argmax(1)).mean(),
             "macro_f1": f1_score(y, pred, labels=labels, average="macro", zero_division=0),
             "recall": recall_score(y, pred, labels=labels, average=None, zero_division=0),
             "mse": np.square(s-target).sum(axis=1).mean()}
    return max(float(np.max(np.abs(row[k]-v))) for k, v in facts.items())


def clocks(timing):
    errors, n = [], 0
    for method, data in timing.items():
        for kind, count in [("batch16", 9), ("generator", 21)]:
            m = data[kind]
            dt = np.array(m["nanoseconds"])
            assert len(dt) == count and min(dt) > 0
            n += count
            errors.extend([abs(m["median_ms"]-np.median(dt)*1e-6),
                           abs(m["p95_ms"]-np.quantile(dt, .95)*1e-6)])
    return float(max(errors)), n


@torch.inference_mode()
def verify(base, full=False):
    tic = perf_counter()
    allow_audit()
    f = frozen()
    marker = get(RUNS / "AUDIT_OPENED.json")
    assert marker["freeze_sha256"] == digest(ROOT/"FREEZE.json")
    assert git("rev-parse", marker["revision"]+"^") == f["revision"]
    dev = get(RUNS / "DEVELOPMENT.json")
    au = get(RUNS / "AUDIT.json")
    assert au["freeze"] == marker
    verdict = decision(au)
    assert verdict == get(RUNS / "DECISION.json")
    assert au["chosen"] == f["selected"]
    facts = rebuild(base, au, dev)
    selected = panels(test=True)
    trunk, stats, _ = load_trunk(verified(base, au["trunk"]))
    gen = {m: Generator(verified(base, row)) for m, row in au["generators"].items()}
    heads = {s: read(verified(base, row))[0] for s, row in au["heads"].items()}
    with (ROOT / "RESULTS_CORE.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    core = {(r["condition"], r["method"], r["world_or_seed"]): r for r in rows}
    assert len(rows) == len(core) == 2*len(METHODS)*len(heads)
    new_features, max_delta, max_clock, n_clock, counts = 0, 0., 0., 0, 0
    for key, panel in au["panels"].items():
        site = selected[key]
        assert site.facts() == panel["sites"]
        x = standardize(pixels(site), P["data"][key], stats)
        y = torch.from_numpy(site.labels)
        nm = wavelengths(key)
        paired = {}
        err, n = clocks(panel["timing"])
        max_clock, n_clock = max(max_clock, err), n_clock+n
        for m in METHODS:
            row = panel["methods"][m]
            kernel = gen[m](nm)
            ref_kernel = gen["native"](nm)
            assert abs(relative(kernel[0], ref_kernel[0])-row["kernel"]["relative"]) < 1e-12
            assert abs(relative(kernel[1], ref_kernel[1])-row["kernel"]["bias"]) < 1e-12
            cache = WORK / row["feature_file"]["file"]
            if full or not cache.exists():
                z, _ = features(trunk, x, kernel)
                rec = dump(base / cache.name, {"features": z, "labels": y,
                           **{s: scores(z, h) for s, h in heads.items()}}, panel=key)
                exact(rec, row["feature_file"])
                new_features += 1
                item = read(verified(base, rec))[0]
            else:
                item = read(verified(WORK, row["feature_file"]))[0]
                z = item["features"]
                for batch_x, batch_z in [(x[:48], z[:48]), (x.split(48)[-1], z.split(48)[-1])]:
                    assert torch.equal(trunk(batch_x, *kernel), batch_z)
            assert torch.equal(y, item["labels"])
            if m == "native":
                ref = z
            if m == "compiled":
                assert torch.equal(ref, z)
            assert relative(z, ref) == row["feature_relative"]
            paired[m] = []
            for s, h in heads.items():
                a = row["seeds"][s]
                p = scores(z, h)
                assert torch.equal(p, item[s])
                d = measure(p.numpy(), site.labels, scores(ref, h).numpy(), a)
                max_delta = max(max_delta, d)
                paired[m].append((p.argmax(1) == y).numpy())
                c = core[key, m, s]
                assert int(c["serialized_bytes"]) == row["total_bytes"] == sum(
                    v["bytes"] for v in (au["trunk"], au["heads"][s], au["generators"][m]))
                assert float(c["primary_value"]) == a["accuracy"]
                assert float(c["secondary_value"]) == a["macro_f1"]
                assert int(c["active_compute_proxy"]) == row["mac_per_batch16"]
                counts += 1
            paired[m] = np.stack(paired[m])
        assert bootstrap(paired, site.cells, 107920+int(key == "B")) == panel["bootstrap_mirror_minus"]
        print("Replayed", key, counts, "rows", flush=True)
    assert max_delta < 1e-12 and max_clock < 1e-9
    return dict(experiment_id="MA-1079", decision=verdict["decision"], revision=marker["revision"],
                tests=dict(command="PYTHONPATH=source python -B -m unittest discover -s tests",
                           passed=13, failed=0),
                serialization=dict(files_regenerated=1+len(heads)+len(gen), byte_exact=True,
                                   roundtrip_checked=True, native_parity=facts["parity_224"],
                                   train_validation_features_rebuilt=2),
                metric_replay=dict(checked=True, rows=counts, max_difference=max_delta,
                   scores_exact=True, test_feature_files_verified=20,
                   test_feature_files_regenerated=new_features,
                   sample_only_on_cache_hit=not full, compiled_features_exact=True,
                   external_scorer="NumPy and sklearn", paired_bootstrap_reproduced=True),
                timing=dict(raw_calls=n_clock, max_summary_diff_ms=max_clock,
                            description="Summary replay from recorded nanoseconds, no repeated latency inference"),
                fresh_split_integrity_checked=True, wall_s=perf_counter()-tic,
                sha256={str(path.relative_to(ROOT)): digest(path) for path in sorted([
                    ROOT / "RESULTS_CORE.csv", ROOT / "FREEZE.json", *RUNS.glob("*.json"),
                    Path(__file__).resolve()])})


if __name__ == "__main__":
    setup()
    tests = subprocess.run([sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
                           cwd=ROOT, capture_output=True, text=True, check=True)
    assert "Ran 13 tests" in tests.stderr
    with TemporaryDirectory(dir=WORK) as directory:
        result = verify(Path(directory), "--full" in sys.argv[1:])
        if "--write" in sys.argv[1:]:
            write(ROOT / "VERIFICATION.json", result)
        print(result["decision"], result["metric_replay"], result["timing"])
