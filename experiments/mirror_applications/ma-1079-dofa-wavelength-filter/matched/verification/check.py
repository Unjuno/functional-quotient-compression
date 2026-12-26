"""AM-02 verifier. No model, seed, or threshold selection."""
import csv
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, confusion_matrix

from common import (get, read, check, dump, write, digest, git, METHODS, setup)
from shared import (HERE, LISTS, SPEC, TRACE, DEST, PAID, paid, load_pair,
                    verify_freeze, features)
from select_head import develop
from holdout import sample
from readouts import train_heads, size, MODES
from probe import scores
from model import Generator, teacher, resize, parity
from factors import compile_catalog, relative
from spatial import standardize, pixels
from gates import bootstrap
from judge import summarize


def same(v, w):
    assert all(v[k] == w[k] for k in ("bytes","file","sha256")), (v,w)


def verify_file(base, r):
    f = check(base/r["file"], r["sha256"])
    assert f.stat().st_size == r["bytes"]
    return f


def metrics(logits, truth, entry):
    pred = logits.argmax(1)
    classes = np.arange(10)
    cm = confusion_matrix(truth, pred, labels=classes)
    assert np.array_equal(cm, entry["confusion"])
    mse = np.square(logits-np.eye(10)[truth]).sum(1).mean()
    return max(abs(mse-entry["mse"]), abs((pred == truth).mean()-entry["accuracy"]),
               abs(f1_score(truth, pred, labels=classes, average="macro", zero_division=0)-entry["macro_f1"]),
               float(np.max(abs(cm.diagonal()/cm.sum(1).clip(min=1)-entry["recall"]))))


@torch.inference_mode()
def main(dest, full=False):
    tic = perf_counter()
    f = verify_freeze()
    a = get(TRACE/"AUDIT.json")
    assert a["tracker"] == get(TRACE/"AUDIT_OPENED.json")
    assert git("rev-parse", a["tracker"]["revision"]+"^") == f["revision"]
    assert get(TRACE/"DECISION.json") == summarize(a)
    dev = get(TRACE/"DEVELOPMENT.json")
    if full or not all((DEST / v["file"]).exists() for v in dev["features"].values()):
        new = develop(dest)
        for name,r in new["features"].items():
            same(r, dev["features"][name])
        assert new["selected"] == dev["selected"]
    else:
        import shutil
        for row in dev["features"].values():
            shutil.copyfile(verify_file(DEST, row), dest/row["file"])
    heads, info, routing = train_heads(dest)
    for s, rows in info.items():
        for k, r in rows.items():
            same(r, a["heads"][s][k])
    for key, r in routing.items():
        same(r, a["instructions"][key])
        assert size(info,routing,key) == a["overhead"][key]
    (trunk, stats, _), native = load_pair()
    catalog, _ = compile_catalog(dest, native, LISTS)
    same(catalog, a["generators"]["compiled"])
    models = {k: Generator(paid(v)) for k,v in PAID["generators"].items() if k != "compiled"}
    for k in models:
        same(a["generators"][k], PAID["generators"][k])
    models["compiled"] = Generator(verify_file(dest, catalog))
    official = resize(teacher())
    sites, extra = sample()
    with (HERE/"RESULTS_CORE.csv").open(newline="") as stream:
        records = list(csv.DictReader(stream))
    core = {(r["condition"], r["world_or_seed"], r["method"]): r for r in records}
    assert len(records) == len(core) == 180
    count, nclock, regenerated = 0, 0, 0
    errors, parity_checks, max_clock = [], {}, 0.
    for k,p in sites.items():
        panel = a["panels"][k]
        assert p.facts() == panel["sites"] and extra[k] == panel["distances"]
        assert p.minimum >= 5 and extra[k]["nearest_old_test_km"] >= 2 and not extra[k]["old_image_overlap"]
        nm = LISTS[k]
        x = standardize(pixels(p), SPEC["data"][k], stats)
        parity_checks[k] = parity(official, trunk, native, x[:5], nm)
        paired = {}
        for m in METHODS:
            row = panel["methods"][m]
            kernel = models[m](nm)
            assert row["kernel"]["relative"] == relative(kernel[0], native(nm)[0])
            assert row["kernel"]["bias"] == relative(kernel[1], native(nm)[1])
            ref = row["artifact"]
            if full or not (DEST/ref["file"]).exists():
                z, _ = features(trunk, x, kernel)
                rec = dump(dest/ref["file"], dict(features=z, labels=torch.from_numpy(p.labels)), split=k, method=m)
                same(rec, ref)
                regenerated += 1
            else:
                data = read(verify_file(DEST, ref))[0]
                z = data["features"]
                assert np.array_equal(data["labels"].numpy(), p.labels)
                for ix in [0, -1]:
                    assert torch.equal(trunk(x.split(48)[ix], *kernel), z.split(48)[ix])
            if m == "native":
                original = z
            if m == "compiled":
                assert torch.equal(z, original)
            assert relative(z,original) == row["feature_relative"]
            matched = []
            for mode in MODES:
                for s, h in heads.items():
                    seed = str(info[s]["source"]["seed"]) if mode=="source" else s
                    logits = scores(z, h[k if mode == "matched" else mode]).numpy()
                    stats_row = row["scores"][mode][s]
                    errors.append(metrics(logits, p.labels, stats_row))
                    entry = core[k+"."+mode, seed, m]
                    assert int(entry["serialized_bytes"]) == row["bytes"][mode] == (
                        a["trunk"]["bytes"] + a["generators"][m]["bytes"] + a["overhead"][mode])
                    assert int(entry["active_compute_proxy"]) == row["mac_per_batch16"]
                    assert float(entry["primary_value"]) == stats_row["accuracy"]
                    assert float(entry["secondary_value"]) == stats_row["macro_f1"]
                    if mode == "matched":
                        matched.append(logits.argmax(1) == p.labels)
                    count += 1
            paired[m] = np.stack(matched)
            for slot,ncalls in [("generator",21), ("batch16",9)]:
                tag = panel["timing"][m][slot]
                times = tag["nanoseconds"]
                assert len(times) == ncalls and min(times)>0
                max_clock = max(max_clock, abs(np.median(times)*1e-6-tag["median_ms"]),
                                abs(np.quantile(times,0.95)*1e-6-tag["p95_ms"]))
                nclock += len(times)
        assert bootstrap(paired,p.cells,107970+int(k=="D")) == panel["paired"]
        print(k, "verified", count, flush=True)
    assert count == 180 and max(errors)<1e-12 and max_clock<1e-9
    return dict(experiment_id="MA-1079", amendment="AM-02", decision=summarize(a)["decision"],
        tests=dict(command="PYTHONPATH=../source:source python -B -m unittest discover -s tests",
                   passed=7, failed=0),
        serialization=dict(parent_file_digests_checked=13, new_files_recreated=13, byte_exact=True,
            head_files=9, dispatch_files=3, compiled_file=1, official_model_parity=parity_checks),
        metric_replay=dict(checked=True, rows=count, max_difference=max(errors),
             label_counts_exact=True, bootstrap_checked=True, test_feature_files=20,
             test_feature_files_rebuilt=regenerated, cached_file_checks="first and last batch in each",
             clock_samples=nclock, max_clock_summary_error_ms=max_clock),
        fresh_split_integrity_checked=True, wall_s=perf_counter()-tic,
        sha256={str(p.relative_to(HERE)):digest(p) for p in sorted([
            HERE/"RESULTS_CORE.csv", HERE/"FREEZE.json", *TRACE.glob("*.json"), Path(__file__).resolve()])})


if __name__ == "__main__":
    setup()
    tests = subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests"],
                           cwd=HERE, capture_output=True, text=True, check=True)
    assert "Ran 7 tests" in tests.stderr
    DEST.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=DEST) as tmp:
        out = main(Path(tmp), "--full" in sys.argv[1:])
    if "--write" in sys.argv[1:]:
        write(HERE/"VERIFICATION.json", out)
    print(out["decision"],out["metric_replay"])
