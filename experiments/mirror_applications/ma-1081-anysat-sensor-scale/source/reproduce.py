"""Rebuild caches and paid files without changing the committed record or refitting on test."""

import argparse
import contextlib
import tempfile
from pathlib import Path
from time import perf_counter

import torch
from bundle import load, released, restore, save_backbone, store
from contract import (
    LOCK,
    LOG,
    OPEN,
    SEEDS,
    TAGS,
    VIEWS,
    WORK,
    check,
    digest,
    environment,
    git,
    locked,
    read,
    require_open,
    setup,
    write,
)
from encode import cells, code, extract
from fitting import fit
from geography import catalog, obtain
from heads import restore_head, save_head
from sampling import make


def sans_clock(x):
    if not isinstance(x, dict):
        return x
    omit = {"wall_s", "prepare_s", "optimization_s", "seconds", "wall_s_this_call"}
    return {k: sans_clock(y) for k, y in x.items() if k not in omit}


def same(fresh, original):
    if sans_clock(fresh) != sans_clock(original):
        raise AssertionError("mismatch, excluding the wall clock")


def ensure_sealed_history():
    locked()
    require_open()
    prefix = git("rev-parse", "--show-prefix")
    revision = read(OPEN)["revision"]
    assert git("show", revision + ":" + prefix + LOCK.name) == LOCK.read_text().strip()
    assert not git(
        "ls-tree",
        revision,
        "--",
        "runs/OPENED.json",
        "runs/DATA_TEST.json",
        "runs/FEATURE_TEST.json",
        "runs/TIMING.json",
    )
    assert git("rev-parse", revision + "^") == read(LOCK)["revision"]
    git("merge-base", "--is-ancestor", revision, "HEAD")
    assert read(LOCK)["opened"] is False


@contextlib.contextmanager
def output(rebuild):
    if rebuild:
        yield WORK
    else:
        with tempfile.TemporaryDirectory(dir=WORK) as folder:
            yield Path(folder)


def roundtrip(rec, folder):
    vals, meta = load(rec)
    assert rec == store(folder / rec["file"], vals, **meta)


@torch.inference_mode()
def backbone(rebuild):
    doc = read(LOG / "BACKBONE.json")
    with output(rebuild) as dest:
        enc = save_backbone(released(), dest)
        for k, v in enc.items():
            assert doc[k] == v
    rec = doc["reduced"]
    with output(False) as dest:
        roundtrip(rec, dest)
        net = restore(rec, dest)
        assert set(net.config["modalities"]["all"]) == {"s1", "s2", "spot"}
    assert doc["synthetic_parity"] == {"s1": 0.0, "s2": 0.0, "spot": 0.0}
    print("encoder and projector files agree", flush=True)
    return {"exact": 5, "reduced": rec, "full": doc["full_state_serialized"]}


def data(split, rebuild):
    orig = read(LOG / ("DATA_" + split.upper() + ".json"))
    obtain(split)
    with output(rebuild) as dest:
        actual = make(split, dest)
        same(actual, orig)
    for rec in orig["records"].values():
        check(WORK / rec["file"], rec["sha256"], rec["bytes"])
    return len(orig["records"])


def features(split, rebuild):
    doc = read(LOG / ("FEATURE_" + split.upper() + ".json"))
    count = {"train": 72, "dev": 20, "test": 64}[split]
    assert set(doc["features"]) == {code(*k) for k in cells(split)}
    for row in doc["features"].values():
        assert row["parity_max"] == 0 and row["parity_examples"] == 2
        assert row["images"] == count and row["tokens"] == 576 * count
    if rebuild:
        same(extract(split), doc)
    for v in doc["features"].values():
        rec = v["features"]
        check(WORK / rec["file"], rec["sha256"], rec["bytes"])
    return count * len(doc["features"])


def fitted(rebuild):
    orig = read(LOG / "FIT.json")
    with output(rebuild) as dest:
        doc = fit(dest)
        same(doc, orig)
    n = 0
    with output(False) as dest:
        for seed in SEEDS:
            table = orig["final"][str(seed)]["artifacts"]
            assert set(table) == set(VIEWS)
            for policy, rec in table.items():
                net, p = restore_head(rec)
                assert policy == p and rec == save_head(net, p, seed, dest)
                n += 1
    return {
        "development": len(TAGS),
        "fresh": len(SEEDS) * len(TAGS),
        "paid_policy_files": n,
        "exact_orders_losses_dev_scores_and_paid_hashes": True,
    }


def record(stage, value, start):
    doc = {
        "stage": stage,
        "lock_sha256": digest(LOCK),
        "fit_sha256": digest(LOG / "FIT.json"),
        "environment": environment(),
        "replayed": value,
        "wall_s": perf_counter() - start,
    }
    write(WORK / ("replay-" + stage + ".json"), doc)
    print(stage, "verified in", round(doc["wall_s"], 1), "seconds", flush=True)


def main(stage, rebuild):
    t = perf_counter()
    locked()
    if stage in ("development", "all"):
        assert read(LOG / "INPUTS.json") == catalog()
        encoder = backbone(rebuild)
        arrays, encoded = 0, 0
        for key in ["train", "dev"]:
            arrays += data(key, rebuild)
            encoded += features(key, rebuild)
        record(
            "development",
            {"encoder": encoder, "input_arrays": arrays, "encoded": encoded, "reencoded": rebuild},
            t,
        )
    if stage in ("fit", "all"):
        t = perf_counter()
        res = fitted(rebuild)
        record("fit", res, t)
    if stage in ("test", "all"):
        ensure_sealed_history()
        t = perf_counter()
        arrays = data("test", rebuild)
        encoded = features("test", rebuild)
        record("test", {"input_arrays": arrays, "encoded": encoded, "reencoded": rebuild}, t)


if __name__ == "__main__":
    opts = argparse.ArgumentParser(description=__doc__)
    opts.add_argument("stage", choices=["development", "fit", "test", "all"])
    opts.add_argument(
        "--rebuild",
        action="store_true",
        help="rebuild all cached features for the indicated split and materialize paid models",
    )
    args = opts.parse_args()
    setup()
    main(args.stage, args.rebuild)
