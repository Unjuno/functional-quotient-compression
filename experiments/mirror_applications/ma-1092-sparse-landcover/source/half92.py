import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from score92 import f1, get
from train92 import call, data, fit, load, pack, pairs, select


def main():
    torch.set_num_threads(1)
    x, y = data("dev")
    z, t = data("fresh")
    old = [select(y, p, 40, 92) for p in pairs[:2]]
    u = x[torch.cat([r[0] for r in old])]
    common = {"mu": u.mean(0), "sd": u.std(0).clamp_min(0.0001), "shared": None}
    x = (x - common["mu"]) / common["sd"]
    out = []
    for r in get("fresh-pred")["rows"]:
        if r["method"] != "independent":
            continue
        chosen = old + [
            (torch.tensor(i), (y[i] == p[0]).float())
            for i, p in zip(r["indices"], pairs[2:])
        ]
        heads = [fit("independent", None, x[i], v) for i, v in chosen]
        assert (
            hashlib.sha256(pack("independent", common, heads)).hexdigest() == r["sha"]
        )
        half = [{k: v.half() for k, v in h.items()} for h in heads]
        b = pack("independent", common, half)
        small = pack("independent", common, half[:2])
        d = {k: v.float() for k, v in load(b).items()}
        start = time.perf_counter()
        pred = [
            (call("independent", d, i, z[(t == a) | (t == c)]) > 0).int().tolist()
            for i, (a, c) in enumerate(pairs)
        ]
        wall = time.perf_counter() - start
        v = [
            f1(t[(t == a) | (t == c)].numpy() == a, np.array(p))
            for (a, c), p in zip(pairs, pred)
        ]
        out.append(
            {
                "seed": r["seed"],
                "shots": r["shots"],
                "increment": len(b) - len(small),
                "total": len(b),
                "sha": hashlib.sha256(b).hexdigest(),
                "flips": int((np.array(pred) != np.array(r["pred"])).sum()),
                "wall": wall,
                "f1": np.mean(v[2:]),
            }
        )
    print(out[0], sum(r["flips"] for r in out), np.mean([r["f1"] for r in out]))
    Path("runs/half.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
