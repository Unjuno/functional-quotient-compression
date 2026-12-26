"""Interleaved matched and reverse path order, no training."""
import hashlib
import json
import os
import time

import numpy as np
import torch

from paths import HERE, NAMES, CONFIG, BATCHES, TARGET, paths, encode_path, decode_path
from cohorts import init, AUDIT, CACHE, PANELS, frozen, dataset, environment, sha, save
from serving import restore, resident
from trial import predictions

RAW = HERE / "runs/paired.json"


def models_for(panel, seed, rows):
    folder = CACHE / "recreated" / f"{panel}_{seed}"
    selected = {}
    for k in ["dhe", "rotate.1024", "stored.dhe.1024", "stored.rotate.1024"]:
        path = folder / (k + ".bin")
        assert sha(path) == rows[panel, seed, k]["sha256"]
        selected[k] = restore(path.read_bytes())
    return paths(selected)


def features(x, keys, batch):
    shifts = np.linspace(0, len(x) - batch, 192, dtype=int)
    examples = [x[start:start + batch] for start in shifts]
    member = np.isin(x[:, 1].numpy(), keys.numpy())
    counts = [int(member[j:j + batch].sum()) for j in shifts]
    return examples, counts


@torch.inference_mode()
def timing(x, keys, seed, servers):
    samples = []
    for batch in BATCHES:
        trace, counts = features(x, keys, batch)
        rng = np.random.default_rng(107698 + seed + batch)
        times = {name: [] for name in NAMES}
        for j in range(-16, 192):
            order = rng.permutation(len(NAMES)).tolist()
            window = trace[j]
            for i in order + order[::-1]:
                name = NAMES[i]
                m = servers[name]
                start = time.perf_counter_ns()
                m(window)
                latency = time.perf_counter_ns() - start
                if j >= 0:
                    times[name].append(latency)
        samples.append(dict(batch=batch, hits=counts, ns=times))
    return samples


@torch.inference_mode()
def run():
    assert not RAW.exists()
    f = frozen()
    cpu = min(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {cpu})
    init()
    assert f["k"] == 1024
    a = json.loads(AUDIT.read_text())
    records = {(r["panel"], r["seed"], r["name"]): r for r in a["records"]}
    start = time.perf_counter()
    out = []
    for w in PANELS:
        p = w["name"]
        _, sample, keys, parts = dataset(w, audit=True)
        assert parts == a["parts"][p]
        for s in f["seeds"]:
            folder = TARGET / f"{p}_{s}"
            folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            kit = models_for(p, s, records)
            servers, scores, meta = {}, {}, {}
            for name in NAMES:
                m = kit[name]
                path = folder / (name + ".bin")
                raw = encode_path(m)
                if path.exists():
                    assert path.read_bytes() == raw
                else:
                    path.write_bytes(raw)
                server = decode_path(path.read_bytes())
                assert encode_path(server) == raw
                servers[name] = server
                z = predictions(server, sample)
                assert np.array_equal(z, predictions(m, sample)) and np.isfinite(z).all()
                scores[name] = z
                ref = "rotate.lazy" if name.startswith("rotate.") else "dhe.direct"
                err = float(np.abs(z - scores[ref]).max())
                assert err <= 2e-5
                meta[name] = dict(bytes=path.stat().st_size, resident=resident(server), sha256=sha(path),
                                  logit_sha256=hashlib.sha256(z.astype("<f4").tobytes()).hexdigest(),
                                  max_error=err)
            elapsed = timing(sample.x, keys[1024], s, servers)
            row = dict(panel=p, seed=s, files=meta, timings=elapsed)
            save(folder / "run.json", row)
            print(p, s, len(elapsed), time.perf_counter() - start, flush=True)
            out.append(row)
    save(RAW, dict(experiment_id="MA-1076", amendment="AM-01", config_sha256=sha(CONFIG),
                   sources={k:sha(HERE / "source" / k) for k in ("paths.py", "measure.py")},
                   original_sha256=sha(AUDIT), environment=environment(), pinned_cpu=cpu,
                   wall_s=time.perf_counter() - start, records=out))


if __name__ == "__main__":
    run()
