"""Independent test of the frozen encoder, paid states, paired metrics and selection."""

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import torch
from audit82 import csv_data, payloads
from develop import choose, fit_heads, sha
from images82 import geo, panels
from metrics82 import SEEDS, summarize
from shared82 import (
    LOCK,
    LOG,
    OPEN,
    ROOT,
    TAGS,
    WORK,
    check_lock,
    digest,
    git,
    load,
    opened,
    read,
    save,
    write,
)
from sklearn.metrics import f1_score
from spectral import export, parity, prepare, project


def tests():
    run = subprocess.run(
        [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"],
        capture_output=True,
        text=True,
        check=True,
    )
    print(run.stderr, flush=True)
    assert "Ran 11 tests" in run.stderr


def timing(times):
    for kind, n in [("full", 7), ("patch", 51)]:
        assert set(times[kind]) == set(TAGS)
        for v in times[kind].values():
            x = v["ns"]
            assert len(x) == n and min(x) > 0
            assert v["ms"] == median(x) / 1e6
            assert abs(v["images_s"] - 4000000000 / median(x)) < 1e-8
            assert abs(v["p95"] - np.percentile(x, 95) / 1e6) < 1e-6


def direct_predict(z, head):
    a = (z - head["mu"]).numpy().astype("float64")
    return (a @ head["w"].numpy()).argmax(1)


@torch.inference_mode()
def main(record):
    start = perf_counter()
    check_lock()
    opened()
    tests()
    doc = read(LOG / "DEVELOPMENT.json")
    site = read(LOG / "SITES.json")
    pred = read(LOG / "PREDICTIONS.json")
    audit = read(LOG / "AUDIT.json")
    times = read(LOG / "TIMING.json")
    timing(times)
    assert (
        git("show", read(OPEN)["commit"] + ":./FREEZE.json") == LOCK.read_text().strip()
    )
    assert not git(
        "ls-tree",
        read(OPEN)["commit"],
        "--",
        "runs/OPENED.json",
        "runs/SITES.json",
        "runs/AUDIT.json",
    )
    enc, patch, heads = payloads(doc)
    train = panels()
    test = panels(True)["test"]
    assert site["names"] == test.names and site["y"] == test.labels.tolist()
    assert site["cells"] == test.cells and site["facts"] == test.facts()
    assert test.minimum >= 5
    tr, va = train.values()
    y, t = torch.tensor(tr.labels), torch.tensor(va.labels)
    assert (
        doc["images"]["train"]["names"] == tr.names
        and doc["images"]["val"]["names"] == va.names
    )
    raw = geo.pixels(test)
    assert sha(raw) == site["sha256"]
    dv = prepare(torch.cat([geo.pixels(tr), geo.pixels(va)]), enc.stats)
    x = prepare(raw, enc.stats)
    parity_results = {k: parity(x[:2], enc, patch[k], k) for k in ["native", "heads16"]}
    counts = 0
    checks = 0
    with tempfile.TemporaryDirectory(dir=WORK) as td:
        path = Path(td)
        c, pp = export(tr.classes, path)
        assert c == doc["common"] and pp == doc["patches"]
        for tag in TAGS:
            r = doc["records"][tag]
            dev = load(r["features"])[0]["features"]
            assert sha(dev) == r["trace"]["sha256"]
            if tag == "native":
                reg, curve = choose(dev[: len(y)], y, dev[len(y) :], t)
                assert reg == doc["reg"] and curve == doc["curve"]
            res = fit_heads(tag, dev[: len(y)], y, dev[len(y) :], t, doc["reg"], path)
            assert res == r["heads"]
            state = audit["traces"][tag]
            assert state["lock"] == digest(LOCK) and state["split"] == sha(raw)
            z = load(state["features"])[0]["features"]
            assert sha(z) == state["trace"]["sha256"]
            for part, reference in [(dv, dev), (x, z)]:
                for b in [0, (len(part) - 1) // 4 * 4]:
                    chunk = part[b : b + 4]
                    got = enc.run(project(chunk, patch[tag], tag), tag)
                    assert torch.equal(got, reference[b : b + 4])
                    checks += len(got)
            for s in SEEDS:
                guess = direct_predict(z, heads[tag][s])
                assert guess.tolist() == pred[tag][s]
                counts += len(guess)
                head = r["heads"][s]["file"]
                data, meta = load(head)
                assert save(path / head["file"], data, meta) == head
            print("checked", tag, flush=True)
    rows, report = summarize(pred, doc, times, site)
    assert csv_data(rows) == (ROOT / "RESULTS_CORE.csv").read_text()
    assert all(report[k] == audit[k] for k in report)
    for row in rows:
        guess = pred[row["method"]][row["seed"]]
        ref = f1_score(
            test.labels, guess, labels=list(range(10)), average="macro", zero_division=0
        )
        assert abs(row["macro_f1"] - ref) < 1e-12
    out = {
        "experiment_id": "MA-1082",
        "verification_passed": True,
        "decision": report["decision"]["decision"],
        "tests": {"passed": 11, "failed": 0},
        "rows": len(rows),
        "prediction_agreement": counts,
        "forward_replays": checks,
        "upstream_parity": parity_results,
        "patch_exports": 10,
        "paid_probes": 36,
        "freeze": read(OPEN)["commit"],
        "hashes": {
            q.name: digest(q)
            for q in [*LOG.glob("*.json"), ROOT / "RESULTS_CORE.csv", LOCK]
        },
    }
    if record:
        write(ROOT / "VERIFICATION.json", out)
    else:
        assert out == read(ROOT / "VERIFICATION.json")
    print(out["decision"], counts, checks, perf_counter() - start, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--record", action="store_true")
    main(p.parse_args().record)
