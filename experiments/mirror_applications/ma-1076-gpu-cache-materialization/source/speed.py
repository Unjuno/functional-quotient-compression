"""Pinned CPU serving trace with identical chronological batches per model."""
import time

import numpy as np
import torch

from serving import NAMES


def schedule(n, seed, batch):
    assert n >= batch
    shifts = np.linspace(0, n - batch, num=192, dtype=np.int64)
    rng = np.random.default_rng(107699 + seed + batch)
    permutations = rng.permutation
    return shifts, [permutations(len(NAMES)) for _ in range(208)]


def reduce_times(ns, batch):
    assert len(ns) == 192 and min(ns) > 0
    elapsed = np.array(ns, dtype=np.float64) * 1e-6
    p50, p95, p99 = np.quantile(elapsed, [.50, .95, .99]).tolist()
    return dict(p50_ms=p50, p95_ms=p95, p99_ms=p99,
                qps=float(batch * 1000 / elapsed.mean()), n=len(ns), total_ms=float(elapsed.sum()))


@torch.inference_mode()
def time_block(servers, sample, panel, seed, keys):
    assert set(servers) == set(NAMES) and torch.get_num_threads() == 1
    records = []
    for batch in (1, 64, 512):
        starts, order = schedule(len(sample), seed, batch)
        hits = {k: np.isin(sample.x[:, 1].numpy(), ids.numpy()) for k, ids in keys.items()}
        counts = {k: int(sum(a[j:j + batch].sum() for j in starts)) for k, a in hits.items()}
        times = {name: [] for name in NAMES}
        models = [servers[k] for k in NAMES]
        for repeat, indices in enumerate(order):
            start = starts[(repeat - 16) % len(starts)]
            x = sample.x[start:start + batch]
            for j in indices:
                m = models[j]
                begin = time.perf_counter_ns()
                m(x)
                elapsed = time.perf_counter_ns() - begin
                if repeat >= 16:
                    times[NAMES[j]].append(elapsed)
        for name in NAMES:
            k = 0 if "." not in name else int(name.split(".")[-1])
            ns = times[name]
            served = counts.get(k, 0)
            records.append(dict(panel=panel, seed=seed, batch=batch, name=name, ns=ns,
                                hot_requests=served, requests=len(ns) * batch,
                                table_hits=served if name.startswith("stored.") else 0,
                                **reduce_times(ns, batch)))
    return records
