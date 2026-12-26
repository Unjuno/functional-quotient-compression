"""Sequential, hash-locked development and fresh audit. No CUDA substitutes."""
import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch

from cohorts import REPO, P, CACHE, PANELS, BUDGETS, BASES, OPS, TRAIN, DEV, CHOICE, AUDIT, TIMES
from cohorts import init, save, environment, git, hashes, sha, frozen, prepare, dataset
from serving import NAMES, cached, direct, dump, restore, materialize, stats, resident
from gates import masks, quality, assess, base_selection, select
from speed import time_block
from fit import base_fit, private_fit, select_rows, embed_train, BATCH
from data import P as NATIVE

assert NATIVE["baselines"] == BASES and BATCH == TRAIN["batch"]
for k in ("base_epochs", "private_epochs"):
    assert TRAIN[k] == NATIVE["training"][k]


@torch.inference_mode()
def predictions(model, sample):
    return torch.cat([model(x) for x in sample.x.split(4096)]).numpy()


def digest(z):
    return hashlib.sha256(z.astype("<f4", copy=False).tobytes()).hexdigest()


def train_bases(w, seed):
    assert not any(p.exists() for p in (DEV, CHOICE, AUDIT)) and seed in P["development"]["worlds_or_seeds"]
    train, dev, keys, parts = dataset(w)
    root = CACHE / f'dev_{w["name"]}_{seed}'
    root.mkdir(mode=0o700, exist_ok=False)
    results = {}
    for name in BASES:
        payloads = {}
        def checkpoint(epoch, m):
            raw = dump(m)
            assert np.array_equal(predictions(m, dev), predictions(restore(raw), dev))
            if name == "dhe":
                (root / f"{epoch}.bin").write_bytes(raw)
            payloads[str(epoch)] = dict(sha256=hashlib.sha256(raw).hexdigest(), bytes=len(raw))
        _, info = base_fit(name, seed, train, 0 if name == "prior" else max(TRAIN["base_epochs"]), dev, checkpoint)
        assert set(payloads) == set(info["hist"])
        for ep in payloads:
            info["hist"][ep].update(payloads[ep])
        results[name] = info
        print(w["name"], seed, name, round(info["train_s"], 2), flush=True)
    save(root / "baselines.json", dict(panel=w["name"], seed=seed, parts=parts, methods=results, files=hashes()))


def private_models(train, base, keys, seed):
    start = time.perf_counter()
    embeddings = embed_train(base, train)
    shared_s = time.perf_counter() - start
    for k, ids in keys.items():
        start = time.perf_counter()
        selected = select_rows(train, ids)
        index_s = time.perf_counter() - start
        for op in OPS:
            m, history = private_fit(base, op, ids, train, embeddings, selected, seed)
            yield direct(op, k), m, dict(**history, shared_index_s=index_s, shared_embedding_s=shared_s)


def develop():
    assert not any(p.exists() for p in (DEV, CHOICE, AUDIT))
    blocks = []
    for w in PANELS:
        for seed in P["development"]["worlds_or_seeds"]:
            path = CACHE / f'dev_{w["name"]}_{seed}' / "baselines.json"
            row = json.loads(path.read_text())
            assert (row["panel"], row["seed"]) == (w["name"], seed) and row["files"] == hashes()
            blocks.append(row)
    epochs = base_selection(blocks)
    for row in blocks:
        w = next(w for w in PANELS if w["name"] == row["panel"])
        train, dev, keys, parts = dataset(w)
        assert row["parts"] == parts
        epoch = epochs["dhe"]
        path = CACHE / f'dev_{w["name"]}_{row["seed"]}' / f"{epoch}.bin"
        assert sha(path) == row["methods"]["dhe"]["hist"][str(epoch)]["sha256"]
        base = restore(path.read_bytes())
        parts = masks(train, dev, keys)
        row["private"] = {}
        for name, m, history in private_models(train, base, keys, row["seed"]):
            raw = dump(m)
            z = predictions(m, dev)
            assert np.array_equal(z, predictions(restore(raw), dev))
            row["private"][name] = dict(train=history, bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest(),
                                        logit_sha256=digest(z), metrics=quality(dev.y.numpy(), z, parts))
        print("development", row["panel"], row["seed"], flush=True)
    decision = select(blocks)
    save(DEV, dict(experiment_id=P["experiment_id"], audit_opened=False, files=hashes(),
                   records=blocks, selection=decision, environment=environment()))
    print(json.dumps(decision, indent=2))


def freeze():
    assert not any(p.exists() for p in (CHOICE, AUDIT, TIMES, CACHE / "paid"))
    dev = json.loads(DEV.read_text())
    assert not dev["audit_opened"] and dev["files"] == hashes() and select(dev["records"]) == dev["selection"]
    assert git("hash-object", "runs/development.json") == git("rev-parse", "HEAD:./runs/development.json")
    for k in hashes():
        assert git("hash-object", str(REPO / k)) == git("rev-parse", "HEAD:" + k)
    for w in PANELS:
        assert not (CACHE / (w["name"] + "_audit.npy")).exists()
    save(CHOICE, dict(experiment_id=P["experiment_id"], audit_opened=False,
                      hashes=hashes(), development_sha256=sha(DEV), environment=environment(),
                      seeds=P["fresh"]["worlds_or_seeds"], source_commit=git("rev-parse", "HEAD"),
                      **dev["selection"]))


def fitted(train, keys, seed, epochs):
    bases = {}
    for name in BASES:
        m, info = base_fit(name, seed, train, epochs[name])
        bases[name] = m
        info.pop("hist")
        yield name, m, info
    yield from private_models(train, bases["dhe"], keys, seed)


def block(panel, seed, train, test, keys, epochs):
    directory = CACHE / "paid" / f"{panel}_{seed}"
    directory.mkdir(exist_ok=False, parents=True, mode=0o700)
    parts = masks(train, test, keys)
    rows, servers, scores = [], {}, {}
    def deploy(name, m, fit=None, source=None, conversion=0.):
        path = directory / (name + ".bin")
        begin = time.perf_counter()
        raw = dump(m)
        path.write_bytes(raw)
        write_s = time.perf_counter() - begin
        server = restore(path.read_bytes())
        assert dump(server) == raw
        z = predictions(server, test)
        assert np.isfinite(z).all() and np.array_equal(z, predictions(m, test))
        servers[name], scores[name] = server, z
        replay = None
        hits = 0
        if source is not None:
            k = int(name.split(".")[-1])
            hits = int(parts["hit" + str(k)].sum())
            diff = float(np.max(np.abs(z - scores[source])))
            miss = parts["miss" + str(k)]
            cold_diff = float(np.max(np.abs(z[miss] - scores["dhe"][miss])))
            replay = dict(max_logit_difference=diff, max_miss_difference=cold_diff,
                          equivalent=max(diff, cold_diff) <= 2e-5)
        rows.append(dict(panel=panel, seed=seed, name=name, source=source, fit=fit, hits=hits,
                         conversion_s=conversion, write_s=write_s, bytes=path.stat().st_size,
                         resident=resident(server), sha256=sha(path), logit_sha256=digest(z), replay=replay,
                         compute=stats(server, len(test), hits), metrics=quality(test.y.numpy(), z, parts)))
    for name, m, info in fitted(train, keys, seed, epochs):
        deploy(name, m, fit=info)
    for k in BUDGETS:
        for op in ["dhe", *OPS]:
            src = direct(op, k)
            stored, dt = materialize(servers[src], keys[k])
            deploy(cached(op, k), stored, source=src, conversion=dt)
    assert list(servers) == NAMES
    save(directory / "scores.json", rows)
    ledger = time_block(servers, test, panel, seed, keys)
    save(directory / "time.json", ledger)
    return rows, ledger


def audit():
    assert not (AUDIT.exists() or TIMES.exists())
    f = frozen()
    prepare(audit=True)
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    init()
    records, times, meta = [], [], {}
    start = time.perf_counter()
    for w in PANELS:
        panel = w["name"]
        train, test, keys, meta[panel] = dataset(w, audit=True)
        for seed in f["seeds"]:
            rows, ledger = block(panel, seed, train, test, keys, f["epochs"])
            records.extend(rows)
            times.extend(ledger)
            print(panel, seed, len(rows), len(ledger), time.perf_counter() - start, flush=True)
    result = assess(records, times, f)
    save(TIMES, dict(experiment_id=P["experiment_id"], records=times))
    save(AUDIT, dict(experiment_id=P["experiment_id"], records=records, freeze_sha256=sha(CHOICE),
                     latencies_sha256=sha(TIMES), environment=environment(), affinity=cpu,
                     wall_s=time.perf_counter() - start, assessment=result, parts=meta))
    print(result["cpu"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["base", "develop", "freeze", "audit"])
    parser.add_argument("panel", nargs="?")
    parser.add_argument("seed", type=int, nargs="?")
    args = parser.parse_args()
    init()
    if args.action == "base":
        train_bases(next(w for w in PANELS if w["name"] == args.panel), args.seed)
    else:
        {"develop": develop, "freeze": freeze, "audit": audit}[args.action]()
