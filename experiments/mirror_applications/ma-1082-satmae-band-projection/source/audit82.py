import argparse
import csv
import io
from time import perf_counter, perf_counter_ns

import numpy as np
import torch
from develop import extract, predict, sha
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
    manifest,
    opened,
    read,
    save,
    write,
)
from spectral import Encoder, prepare, project


def freeze():
    assert not OPEN.exists() and not LOCK.exists()
    assert not git("status", "--porcelain", "--", ".")
    write(
        LOCK,
        {"revision": git("rev-parse", "HEAD"), "manifest": manifest(), "opened": False},
    )


def benchmark(order, n, warm, f):
    times = {k: [] for k in order}
    for j in range(-warm, n):
        for key in order[j % len(order) :] + order[: j % len(order)]:
            t = perf_counter_ns()
            result = f(key)
            elapsed = perf_counter_ns() - t
            del result
            if j >= 0:
                times[key].append(elapsed)
    return {
        k: {
            "ns": v,
            "ms": float(np.median(v) / 1e6),
            "p95": float(np.quantile(v, 0.95) / 1e6),
            "images_s": float(4e9 / np.median(v)),
        }
        for k, v in times.items()
    }


def clocks(raw, enc, patch, heads):
    x = prepare(raw, enc.stats)

    def full(tag):
        z = project(prepare(raw, enc.stats), patch[tag], tag)
        return predict(enc.run(z, tag), heads[tag]["0"])

    order = np.random.default_rng(108225).permutation(TAGS).tolist()
    return {
        "patch": benchmark(order, 51, 5, lambda k: project(x, patch[k], k)),
        "full": benchmark(order, 7, 2, full),
    }


def payloads(doc):
    enc = Encoder(doc["common"])
    patch = {}
    heads = {}
    for k in TAGS:
        d, m = load(doc["patches"][k])
        assert m["method"] == k
        patch[k] = d
        heads[k] = {s: load(doc["records"][k]["heads"][s]["file"])[0] for s in SEEDS}
    return enc, patch, heads


def csv_data(rows):
    f = io.StringIO()
    c = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    c.writeheader()
    c.writerows(rows)
    return f.getvalue()


@torch.inference_mode()
def audit(resume):
    check_lock()
    doc = read(LOG / "DEVELOPMENT.json")
    enc, patch, heads = payloads(doc)
    if not resume:
        assert git("rev-parse", "HEAD^") == read(LOCK)["revision"]
        with OPEN.open("x") as f:
            import json

            json.dump({"lock": digest(LOCK), "commit": git("rev-parse", "HEAD")}, f)
            f.write("\n")
    opened()
    t = perf_counter()
    p = panels(True)["test"]
    raw = geo.pixels(p)
    x = prepare(raw, enc.stats)
    site = {
        "names": p.names,
        "classes": p.classes,
        "cells": p.cells,
        "y": p.labels.tolist(),
        "facts": p.facts(),
        "sha256": sha(raw),
    }
    write(LOG / "SITES.json", site)
    print(site["facts"], flush=True)
    times_path = LOG / "TIMING.json"
    if not times_path.exists():
        write(times_path, clocks(raw[:4], enc, patch, heads))
    times = read(times_path)
    print("clocks complete", flush=True)
    pred = {}
    trace = {}
    for tag in TAGS:
        tmp = WORK / f"audit-{tag}.json"
        if resume and tmp.exists():
            obj = read(tmp)
            assert obj["lock"] == digest(LOCK) and obj["split"] == sha(raw)
            z = load(obj["features"])[0]["features"]
            assert obj["trace"]["sha256"] == sha(z)
        else:
            z, tr = extract(enc, x, patch[tag], tag, patch["native"])
            rec = save(WORK / f"test-{tag}.st", {"features": z}, {"tag": tag})
            obj = {
                "features": rec,
                "trace": tr,
                "lock": digest(LOCK),
                "split": sha(raw),
            }
            write(tmp, obj)
        pred[tag] = {k: predict(z, h).tolist() for k, h in heads[tag].items()}
        trace[tag] = obj
        print("scored", tag, flush=True)
    rows, report = summarize(pred, doc, times, site)
    write(LOG / "PREDICTIONS.json", pred)
    write(
        LOG / "AUDIT.json",
        dict(traces=trace, wall_this_call=perf_counter() - t, **report),
    )
    (ROOT / "RESULTS_CORE.csv").write_text(csv_data(rows))
    print(report["decision"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", "audit", "resume"])
    stage = p.parse_args().stage
    if stage == "freeze":
        freeze()
    else:
        audit(stage == "resume")
