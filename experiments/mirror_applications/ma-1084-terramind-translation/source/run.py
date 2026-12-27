import csv
import hashlib
import json
import random
import sys
from pathlib import Path
from time import perf_counter as now
from unittest.mock import patch

import numpy as np
import torch
from factors import methods, recover, solve
from native import build, imports, mods, root
from safetensors.torch import load, save
from sites import sites


def sha(b):
    return hashlib.sha256(b).hexdigest()


def forward(a, i, x, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    tok = next(iter(a.tokenizer.values()))
    orig = tok.decode_tokens
    times = []

    def capture(t, *args, **kw):
        times.extend([now(), t.clone()])
        return orig(t, *args, **kw)

    with patch.object(tok, "decode_tokens", capture):
        t = now()
        y = a({mods[1 - i]: x.clone()}, verbose=False)[mods[i]]
        return y, times[1], times[0] - t, now() - t


def prep(models):
    shared = {}
    maps = []
    tables = []
    stats = []
    for i, a in enumerate(models):
        d = {}
        maps.append(d)
        for k, v in a.sampler.model.state_dict().items():
            if k.endswith(("token_emb.weight", "to_logits.weight")):
                if k.endswith("token_emb.weight"):
                    tables.append(v.clone())
                d[k] = "TABLE"
            else:
                if k in shared:
                    assert torch.equal(shared[k], v)
                shared[k] = v.contiguous()
                d[k] = k
        stats.append(
            {
                m: [
                    getattr(a, "pretraining_" + f)[a.mod_name_mapping[m]]
                    .flatten()
                    .tolist()
                    for f in ["mean", "std"]
                ]
                for m in mods
            }
        )
        assert len(tables) == i + 1 and sum(v == "TABLE" for v in d.values()) == 2
    weights = json.load(open("weights.json"))
    for name, (_, _, digest) in weights.items():
        with open(root / name, "rb") as f:
            assert hashlib.file_digest(f, "sha256").hexdigest() == digest
    files = [n for n in weights if "Tokenizer" in n]
    info = json.dumps(
        dict(
            maps=maps,
            stats=stats,
            files=files,
            targets=mods,
            steps=[1, 4],
            crop=64,
            model="v1_tiny_generate",
        )
    ).encode()
    common = save(shared, metadata={"manifest": info.decode()})
    size = len(common) + sum((root / f).stat().st_size for f in files)
    return common, size, tables


def install(models, common, blob):
    import struct

    def metadata(b):
        return json.loads(b[8 : 8 + struct.unpack("<Q", b[:8])[0]])["__metadata__"]

    cfg = json.loads(metadata(common)["manifest"])
    shared = load(common)
    t = now()
    tables = recover(metadata(blob)["method"], load(blob))
    latency = now() - t
    for i, a in enumerate(models):
        a.sampler.model.load_state_dict(
            {
                k: tables[i] if v == "TABLE" else shared[v]
                for k, v in cfg["maps"][i].items()
            },
            strict=True,
        )
        for m, (mu, sd) in cfg["stats"][i].items():
            for key, z in [("mean", mu), ("std", sd)]:
                getattr(a, "pretraining_" + key)[a.mod_name_mapping[m]] = torch.tensor(
                    z
                )[None, :, None, None]
    return latency, tables


@torch.inference_mode()
def main(stage):
    torch.set_num_threads(3)
    reg = imports()
    models = [build(reg, i) for i in range(2)]
    common, size, tables = prep(models)
    t = now()
    factors = solve(tables)
    print("all fits", now() - t, flush=True)
    seen = set()
    rows = []
    sites_log = {}
    for s in (
        [0]
        if stage == "dev"
        else json.load(open("PROTOCOL.json"))["fresh"]["worlds_or_seeds"]
    ):
        pair, sites_log[s] = sites(s, seen)
        seed = 108400 + s if s else 84
        if not rows:
            ref = [forward(a, i, pair[1 - i], seed) for i, a in enumerate(models)]
        order = methods[1:]
        random.Random(seed).shuffle(order)
        for k in ["native"] + order:
            blob = save(factors[k], metadata={"method": k})
            dt, recon = install(models, common, blob)
            for i, a in enumerate(models):
                y, tok, tt, wall = forward(a, i, pair[1 - i], seed)
                if k == "native":
                    if len(rows) < 2:
                        assert torch.equal(y, ref[i][0]) and torch.equal(tok, ref[i][1])
                    if i == 0:
                        tokens = []
                    tokens.append(tok)
                key = a.mod_name_mapping[mods[i]]
                mu, sd = a.pretraining_mean[key], a.pretraining_std[key]
                err = (y - pair[i]) / sd
                assert err.isfinite().all()

                def vector(x):
                    return json.dumps(x.tolist())

                rows.append(
                    dict(
                        method=k,
                        shard=s,
                        target=mods[i],
                        n=len(y),
                        bytes=size + len(blob),
                        factor_bytes=len(blob),
                        sha=sha(blob),
                        reload_s=dt,
                        relative_error=float(
                            (recon[i] - tables[i]).norm() / tables[i].norm()
                        ),
                        tokens=tok.numel(),
                        agreement=float((tokens[i] == tok).float().mean()),
                        token_s=tt,
                        wall_s=wall,
                        mae=float(err.abs().mean()),
                        rmse=float(err.square().mean().sqrt()),
                        shift=float(((y - pair[i].roll(1, 0)) / sd).abs().mean()),
                        bias=vector(err.mean((0, 2, 3))),
                        pred=vector(((y - mu) / sd).mean((2, 3))),
                        truth=vector(((pair[i] - mu) / sd).mean((2, 3))),
                    )
                )
        print(s, len(rows), rows[-1]["wall_s"], flush=True)
        Path("runs/" + stage + ".json").write_text(
            json.dumps(dict(common=sha(common), sites=sites_log), indent=2)
        )
        with open("runs/" + stage + ".csv", "w") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
