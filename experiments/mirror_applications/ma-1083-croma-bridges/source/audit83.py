import argparse
import csv
import io
from time import perf_counter, perf_counter_ns

import numpy as np
import torch
from bridge83 import install, joint, layer, realize, restore, stems, verify_native
from data83 import assemble, distance, perturb
from io83 import (
    CONDS,
    LOCK,
    LOG,
    OPEN,
    ROOT,
    TAGS,
    WORK,
    allowed,
    compact,
    digest,
    git,
    load,
    manifest,
    read,
    save,
    sha,
    verify_lock,
    write,
)
from judge83 import bootstrap, judge, retrieval, summarize
from train83 import bank, classify, confusion, encode, fused


def freeze():
    assert not LOCK.exists() and not OPEN.exists()
    assert not git("status", "--porcelain", "--", ".")
    write(
        LOCK,
        {"code": git("rev-parse", "HEAD"), "manifest": manifest(), "opened": False},
    )


def payloads(doc):
    net, stats = restore(doc["common"])
    banks = {k: bank(doc["banks"][k]) for k in TAGS}
    heads = {k: load(doc["records"][k]["head"])[0] for k in TAGS}
    return net, stats, banks, heads


def timing(order, func, setup, warm, n):
    records = {k: [] for k in order}
    for j in range(-warm, n):
        i = j % len(order)
        for tag in order[i:] + order[:i]:
            setup(tag)
            start = perf_counter_ns()
            v = func(tag)
            elapsed = perf_counter_ns() - start
            del v
            if j >= 0:
                records[tag].append(elapsed)
    return {
        k: {
            "ns": r,
            "ms": float(np.median(r) / 1e6),
            "p95": float(np.quantile(r, 0.95) / 1e6),
            "images_s": float(4e9 / np.median(r)),
        }
        for k, r in records.items()
    }


def benchmark(net, stats, banks, heads, a, b):
    parts = stems(net, a, b, stats)
    order = np.random.default_rng(108320).permutation(TAGS).tolist()
    layers = {k: [layer(d, j) for j in range(6)] for k, d in banks.items()}

    def setup(k):
        install(net, banks[k], k)

    def bridge(k):
        return [
            realize(parts[key], d, i, k)
            for d in layers[k]
            for i, key in enumerate(("x", "y"))
        ]

    def fusion(k):
        return classify(joint(net, parts), heads[k])

    def full(k):
        return classify(joint(net, stems(net, a, b, stats)), heads[k])

    for k in order:
        setup(k)
        assert torch.equal(full(k), fusion(k))
    return {
        "bridge": timing(order, bridge, setup, 5, 41),
        "joint": timing(order, fusion, setup, 4, 31),
        "full": timing(order, full, setup, 2, 9),
    }


def csv_data(rows):
    f = io.StringIO()
    w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    return f.getvalue()


def tensor_sha(v):
    return sha(v.contiguous().numpy().tobytes())


def outcome(cm, test, doc, rc, times, gaps):
    rows = summarize(doc, test, times, cm, rc)
    ci = bootstrap({k: cm["clean"][k][0] for k in TAGS}, test["events"])
    ci["private_minus_rank60"] = bootstrap(
        {"view": cm["clean"]["private"][0], "rank60": cm["clean"]["rank60"][0]},
        test["events"],
    )["rank60"]
    return rows, ci, judge(rows, test, gaps, ci)


@torch.inference_mode()
def audit(resume):
    verify_lock()
    doc = read(LOG / "FIT.json")
    net, stats, banks, heads = payloads(doc)
    if not resume:
        assert git("rev-parse", "HEAD^") == read(LOCK)["code"]
        with OPEN.open("x") as f:
            f.write(
                compact({"commit": git("rev-parse", "HEAD"), "lock": digest(LOCK)})
                + "\n"
            )
    allowed("test")
    for panel in ("confirm", "test"):
        log = LOG if panel == "confirm" else LOG / "replay"
        log.mkdir(exist_ok=True)
        target = (
            ROOT / "RESULTS_CORE.csv" if panel == "confirm" else ROOT / "REPLAY.csv"
        )
        if resume and (log / "AUDIT.json").exists() and target.exists():
            continue
        run_panel(net, stats, banks, heads, doc, panel, log, target)


def run_panel(net, stats, banks, heads, doc, panel, log, target):
    raw, test = assemble("test", panel)
    gaps = {s: distance(test["centers"], v["centers"]) for s, v in doc["media"].items()}
    print(test["counts"], gaps, flush=True)
    a, b = perturb(raw, test["events"], "clean")
    install(net, banks["native"], "native")
    parity = verify_native(net, stats, a[:2], b[:2])
    write(log / "TEST.json", {"media": test, "distances": gaps, "parity": parity})
    clocks = log / "TIMING.json"
    if not clocks.exists():
        write(clocks, benchmark(net, stats, banks, heads, a[:4], b[:4]))
    times = read(clocks)
    print("clocks complete", flush=True)
    cm = {}
    retrievals = {}
    traces = {}
    for cond in CONDS:
        start = perf_counter()
        a, b = perturb(raw, test["events"], cond)
        st = encode(net, a, b, stats)
        retrievals[cond] = retrieval(st)
        data = {}
        cm[cond] = {}
        refs = {}
        for k in TAGS:
            install(net, banks[k], k)
            f = fused(net, st)
            data[k] = f
            preds = torch.stack([classify(f, heads[t]) for t in [k, "native"]])
            cm[cond][k] = torch.stack([confusion(raw["y"], p) for p in preds])
            refs[k] = {"pred": tensor_sha(preds), "features": tensor_sha(f)}
        assert retrieval(st) == retrievals[cond]
        rec = save(
            WORK / f"{panel}-{cond}-features.st", {**data, **st}, {"condition": cond}
        )
        traces[cond] = {"file": rec, "records": refs, "seconds": perf_counter() - start}
        print(cond, "done", traces[cond]["seconds"], flush=True)
    rows, ci, decision = outcome(cm, test, doc, retrievals, times, gaps)
    write(
        log / "CONFUSIONS.json",
        {s: {k: v.tolist() for k, v in g.items()} for s, g in cm.items()},
    )
    write(
        log / "AUDIT.json",
        {"traces": traces, "retrieval": retrievals, "ci": ci, "decision": decision},
    )
    (target).write_text(csv_data(rows))
    print(decision, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["freeze", "audit", "resume"])
    stage = p.parse_args().stage
    if stage == "freeze":
        freeze()
    else:
        audit(stage == "resume")
