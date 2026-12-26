"""Post hoc deployment diagnostic only. Fold both task rotations into expert rows."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import struct
import time

import numpy as np
import torch
from torch import nn

import events
from inputs import sha
from model import MMoE, payload, restore, SCHEMA
import run


class Folded(nn.Module):
    def __init__(self):
        super().__init__()
        skeleton = MMoE("native")
        self.encoder, self.gates, self.towers = skeleton.encoder, skeleton.gates, skeleton.towers
        self.experts = nn.Linear(24, 2 * 6 * 32)

    def forward(self, x):
        z = self.encoder(x)
        h = self.experts(z).reshape(-1, 2, 6, 32).relu()
        scores = []
        for j in range(2):
            weights = self.gates[j](z).softmax(1)
            scores.append(self.towers[j](torch.bmm(weights[:, None], h[:, j]).squeeze(1)))
        return torch.cat(scores, dim=1)


@torch.no_grad()
def expand(m):
    assert m.method == "mirror"
    # Append the bias column, rotate pairs of affine rows and split off bias again.
    rows = torch.cat([m.experts.weight, m.experts.bias[:,None]], dim=1).reshape(6,16,2,25)
    c, s = m.code.cos()[...,None], m.code.sin()[...,None]
    a, b = rows.unbind(2)
    pair = torch.stack((c*a - s*b, s*a + c*b), dim=-2).reshape(384,25)
    return pair[:,:24].contiguous(), pair[:,24].contiguous()


@torch.no_grad()
def fold(m):
    out = Folded()
    for k in ("encoder", "gates", "towers"):
        getattr(out,k).load_state_dict(getattr(m,k).state_dict())
    w, b = expand(m)
    out.experts.weight.copy_(w)
    out.experts.bias.copy_(b)
    return out.eval()


def encode(m):
    data = []
    layout = []
    for key,t in m.state_dict().items():
        layout.append([key,list(t.shape)])
        data.append(t.numpy().astype("<f4",copy=False).tobytes())
    meta = dict(SCHEMA, method="folded",layout=layout,
                architecture="2x6 affine 24x32, ReLU, softmax mixture, 32x16 ReLU, 16x1 logit")
    header = json.dumps(meta,sort_keys=True,separators=(",",":")).encode()
    return struct.pack("<I",len(header)) + header + b"".join(data)


def decode(blob):
    n, = struct.unpack("<I",blob[:4])
    header = json.loads(blob[4:4+n])
    pos, state = 4+n, {}
    for key, shape in header["layout"]:
        count = int(np.prod(shape))
        state[key] = torch.from_numpy(np.frombuffer(blob, "<f4",count=count,offset=pos)
                                      .copy().reshape(shape))
        pos += 4*count
    m = Folded()
    m.load_state_dict(state,strict=True)
    assert encode(m) == blob
    return m.eval()


@torch.inference_mode()
def interleaved(models, x):
    per = {k:[] for k in models}
    methods = list(models)
    for j in range(105):
        a = j%len(models)
        for k in methods[a:] + methods[:a]:
            t = time.perf_counter_ns()
            models[k](x)
            ns = time.perf_counter_ns()-t
            if j >= 15:
                per[k].append(ns*1e-9)
    return {k:dict(qps=float(len(x)/np.mean(s)),p50_ms=float(1e3*np.median(s)),
                   p95_ms=float(1e3*np.quantile(s,.95))) for k,s in per.items()}


@torch.no_grad()
def evaluate(folder):
    f = run.check_freeze()
    audit = json.loads(run.AUDIT.read_text())
    test = events.encode(events.partition(events.sampled("late"), "audit"))
    results = []
    for seed in f["fresh_seeds"]:
        models = {}
        for name in ("native", "mirror"):
            record = next(r for r in audit["records"] if r["seed"]==seed and r["method"]==name)
            path = folder / f"{seed}_{name}.bin"
            assert sha(path) == record["sha256"]
            models[name] = restore(path.read_bytes())
        m = models["mirror"]
        raw = encode(fold(m))
        other = decode(raw)
        models["folded"] = other
        maxdiff = max(float((m(x)-other(x)).abs().max()) for x in test.x.split(4096))
        samples = []
        for j in range(110):
            start = time.perf_counter_ns()
            wb = expand(m)
            elapsed = time.perf_counter_ns()-start
            if j >= 10:
                samples.append(elapsed)
        results.append(dict(seed=seed, serialized_bytes=len(raw),
                            serialized_sha256=hashlib.sha256(raw).hexdigest(),
                            eager_bytes=len(payload(m)),
                            resident_cache_extra_bytes=sum(t.nbytes for t in wb),
                            dense_macs_per_display=10944,
                            expand_p50_us=float(np.median(samples)*1e-3),
                            max_logit_error=maxdiff, passed=maxdiff<=.0001,
                            timing=interleaved(models,test.x[:1024])))
    run.save(run.RUNS/"folded.json",dict(post_hoc=True, batch=1024,warmups=15,repeats=90,
                                         audit_sha256=sha(run.AUDIT), results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--artifacts", type=Path, default=Path("/tmp/ma1070-artifacts"))
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    evaluate(parser.parse_args().artifacts)
