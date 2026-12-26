"""Independent cache reconstruction. Training never uses held events or coarsening levels."""

import argparse
import tempfile
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch
from bundle import load, released, store
from contract import digest, environment, read, write
from events import assemble, collect, inputs, plan
from frozen import ALL, LOCK, LOG, SEEDS, WORK, D, allowed, cells, init, validate
from readout import restore_policy, save_policy
from representation import (
    features,
    key,
    moments,
    prepare,
    process,
    restore,
    save_encoder,
    test_inputs,
)
from water import run


def strip(x):
    if not isinstance(x, dict):
        return x
    return {
        k: strip(y)
        for k, y in x.items()
        if k not in {"optimization_s", "wall_s", "seconds", "environment"}
    }


@contextmanager
def dest(rebuild):
    if rebuild:
        yield WORK
    else:
        with tempfile.TemporaryDirectory(dir=WORK) as folder:
            yield Path(folder)


def record(stage, replay, t):
    v = {
        "stage": stage,
        "lock": digest(LOCK),
        "fit": digest(LOG / "FIT.json"),
        "environment": environment(),
        "replay": replay,
        "seconds": perf_counter() - t,
    }
    write(WORK / ("checked-" + stage + ".json"), v)
    print("verified", stage, replay, round(v["seconds"], 2), flush=True)


def refit(rebuild):
    doc = read(LOG / "FIT.json")
    with dest(rebuild) as folder:
        fresh = run(folder)
        assert strip(fresh) == strip(doc)
    n = 0
    with dest(False) as folder:
        for seed in SEEDS:
            r = doc["final"][str(seed)]["policies"]
            assert set(r) == set(ALL)
            for k, rec in r.items():
                net, name = restore_policy(rec)
                assert k == name and save_policy(net, k, seed, folder) == rec
                n += 1
    assert n == 45
    return {
        "policies": n,
        "development_fits": 10,
        "transfer_fits": 30,
        "matched_orders_losses_and_hashes": True,
    }


@torch.inference_mode()
def prepare_check(stage, rebuild):
    prep = read(LOG / "PREPARE.json")
    if stage == "test":
        allowed("test")
        doc = read(LOG / "TEST.json")
        splits = ["test"]
    else:
        assert stage == "development" and collect() == plan()
        doc = prep
        splits = ["train", "dev"]
    if rebuild:
        actual = prepare() if stage == "development" else test_inputs()
        assert strip(doc) == strip(actual)
    else:
        with dest(False) as folder:
            for split in splits:
                rec = assemble(split, folder)
                assert rec == doc["media"][split]
                if split == "train":
                    a = moments(inputs(split, rec, folder))
                    assert save_encoder(released(), a, folder) == prep["encoder"]
    enc = prep["encoder"]
    with dest(False) as folder:
        tensors, head = load(enc)
        assert store(folder / enc["file"], tensors, **head) == enc
    net, cal = restore(enc)
    hashes, parity, checked, total = 0, 0, 0, 0
    for split in splits:
        row = doc["media"][split]
        hashes += len(row["hashes"])
        raw = inputs(split, row)
        for s, r in cells(split):
            info = doc["features"][split][key(s, r)]
            assert info["parity_max"] == 0
            parity += 2
            store_z = features(split, s, r)
            assert len(store_z) == info["images"] == D["n"][split] * len(D[split])
            total += len(store_z)
            for idx in [slice(0, 4), slice(-4, None)]:
                z = process(net, cal, s, r, raw, idx)
                assert torch.equal(store_z[idx], z)
                checked += len(z)
        print("checked", split, flush=True)
    return {
        "objects": hashes,
        "encoder_roundtrip": True,
        "feature_images": total,
        "release_parity": parity,
        "feature_examples_replayed": checked,
        "full_rebuild": rebuild,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["development", "fit", "test", "all"])
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="materialize models and all data in the external cache",
    )
    args = parser.parse_args()
    init()
    validate()
    for stage in ["development", "fit", "test"] if args.stage == "all" else [args.stage]:
        t = perf_counter()
        result = refit(args.rebuild) if stage == "fit" else prepare_check(stage, args.rebuild)
        record(stage, result, t)


if __name__ == "__main__":
    main()
