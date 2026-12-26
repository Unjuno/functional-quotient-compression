"""End-to-end batch and isolated generator clocks. No disk reads inside measurements."""
from time import perf_counter_ns
import numpy as np
import torch
from common import METHODS
from model import D, H, S


def macs(method, r, bands=6):
    # Main linear, attention and aggregation MACs. Nonlinearities, indexing,
    # normalization and additions are not part of the proxy.
    length = 129 + bands
    context = (bands*2*H**2 + length*(4*H**2 + 2*2048*H) +
               2*length**2*H + H*D)
    f = S*D
    if method in ("constant", "compiled"):
        return 0
    if method == "linear_nm":
        return bands*f
    if method == "native":
        return context + bands*H*f
    if method in ("mirror", "ls_map"):
        return context + bands*(2*H*r + 2*r*f + S*D*D)
    rank = {"rank_r": r, "private": r, "rank_equal": r+3, "rank_2r": 2*r}[method]
    return context + bands*(H*rank + rank*f + (3*f if method == "private" else 0))


def trunk_macs(bands=6):
    seq = 17
    return 16*D*S*bands + 12*(12*seq*D*D + 2*seq*seq*D) + D*10


def timed(trunk, generators, x, nm, probe, seed):
    assert len(x) == 16
    order = np.random.default_rng(seed).permutation(METHODS).tolist()
    out = {m: {} for m in METHODS}
    # Inference expects a normalized tensor. Both paths include dispatch. No raster IO.
    def batch(gen):
        return torch.nn.functional.linear(trunk(x, *gen(nm)), probe["weight"], probe["bias"])
    for kind, repeats, run in [("generator", 21, lambda g: g(nm)), ("batch16", 9, batch)]:
        traces = {m: [] for m in METHODS}
        for rep in range(-3, repeats):
            for i in range(len(order)):
                m = order[(rep+i) % len(order)]
                g = generators[m]
                t = perf_counter_ns()
                value = run(g)
                dt = perf_counter_ns()-t
                del value
                if rep >= 0:
                    traces[m].append(dt)
        for m, times in traces.items():
            ms = np.array(times)*1e-6
            out[m][kind] = dict(median_ms=float(np.median(ms)), p95_ms=float(np.quantile(ms, .95)),
                                nanoseconds=times)
            if kind == "batch16":
                out[m][kind]["images_per_second"] = float(16000/np.median(ms))
    return out, order
