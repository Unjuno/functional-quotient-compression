"""Rebuild every observed wire digest using one immutable tensor set per method/seed."""

import itertools
import json
import struct
from pathlib import Path

import torch
from run89 import LOG, TRAIN, head, methods, read, restore, save, setup, sha, train


@torch.inference_mode()
def main():
    setup()
    log = read(Path("runs/fresh.json"))
    net = restore(read(LOG / "BACKBONE.json")["reduced"])
    maps, features, y = train(net)
    out = []
    for seed in [89, 189, 289]:
        h = head(features, y, seed)
        for k in methods:
            blob = save(
                dict(h, map=maps[k].contiguous()),
                metadata={
                    "method": k,
                    "sensors": ",".join(TRAIN),
                    "scale": "1:I 2:1 3:1 4:2",
                    "labels": "5 argmax",
                },
            )
            n = struct.unpack("<Q", blob[:8])[0]
            header = json.loads(blob[8 : 8 + n])
            body = blob[8 + n :]
            possible = {}
            for perm in itertools.permutations(header["__metadata__"].items()):
                header["__metadata__"] = dict(perm)
                b = json.dumps(header, separators=(",", ":")).encode().ljust(n, b" ")
                possible[sha(blob[:8] + b + body)] = list(header["__metadata__"])
            rows = [
                r
                for x in log["rows"]
                if x["method"] == k
                for r in x["records"]
                if r["seed"] == seed
            ]
            assert all(
                r["bytes"] == len(blob) and r["sha"] in possible for r in rows
            ), (k, seed, blob[:300])
            out.append(
                {
                    "method": k,
                    "seed": seed,
                    "body_sha": sha(body),
                    "orders": {r["sha"]: possible[r["sha"]] for r in rows},
                }
            )
    Path("runs/replay.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
