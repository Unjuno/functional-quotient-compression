"""Regenerate the external inference artifacts for the committed result, checking every hash."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import events
from model import payload, restore
import run
from inputs import sha


def rebuild(folder):
    frozen = run.check_freeze()
    recorded = json.loads(run.AUDIT.read_text())
    assert recorded["freeze_sha256"] == sha(run.FREEZE)
    if folder.resolve().is_relative_to(run.ROOT.parents[2]):
        raise ValueError("Choose a cache outside Git")
    folder.mkdir(mode=0o700, exist_ok=True, parents=True)
    train, _ = events.early()
    audit = events.encode(events.partition(events.sampled("late"), "audit"))
    for row in recorded["records"]:
        method, seed = row["method"], row["seed"]
        assert seed in frozen["fresh_seeds"]
        base = f"{seed}_{method}"
        model_path, output_path = folder/(base + ".bin"), folder/(base + ".npy")
        if not model_path.exists():
            model, _ = run.fit(method, seed, frozen["selection"][method], train)
            blob = payload(model)
            if hashlib.sha256(blob).hexdigest() != row["sha256"]:
                raise ValueError(f"{base} did not reproduce the paid model hash")
            model_path.write_bytes(blob)
        assert sha(model_path) == row["sha256"]
        if not output_path.exists():
            logits, _ = run.predict(restore(model_path.read_bytes()), audit)
            np.save(output_path,logits.numpy(),allow_pickle=False)
        assert sha(output_path) == row["logit_sha256"]
        print("verified", base, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts",type=Path,default=Path("/tmp/ma1070-artifacts"))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    rebuild(args.artifacts)
