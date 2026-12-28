import torch as t
from torch import nn
from torch.nn.functional import gelu
import numpy as np
import sys, time, json, hashlib, csv
from pathlib import Path

t.set_num_threads(1)
MODES = "tied gain film atoms mlp private mixing mirror".split()
ids = t.cartesian_prod(t.arange(8), t.arange(4), t.arange(2))
seen = (ids[:, 0] + ids[:, 2]) % 4 != ids[:, 1]
idx = ids + t.tensor([0, 8, 12])


def apply(x, w):
    a, b = w.unbind(1)
    return gelu(x @ a) @ b


def world(seed):
    t.manual_seed(seed)
    w = t.randn(1, 2, 8, 8) * 0.32 + t.randn(14, 2, 8, 8)[idx].sum(1) * 0.08
    x = t.randn(64, 96, 8)
    y = apply(x, w)
    return x[seen, :32], y[seen, :32], x[:, 32:], y[:, 32:]


def pair(x, d, mode, inv=False):
    a, b = x[..., ::2], x[..., 1::2]
    c = d.cos() if mode == "mirror" else 1.0
    s = d.sin() if mode == "mirror" else d
    if inv:
        s = -s
    return t.stack([c * a - s * b, s * a + c * b], -1).flatten(-2)


class Model(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.w = nn.Parameter(t.randn(1, 2, 8, 8) * 0.32)
        if m == "private":
            self.w = nn.Parameter(self.w.detach().repeat(64, 1, 1, 1))
        if m not in ("private", "tied"):
            self.code = nn.Parameter(
                t.randn(14, dict(film=8, atoms=2).get(m, 4)) * 0.03
            )
        if m == "mlp":
            self.net = nn.Sequential(nn.Linear(4, 12), nn.GELU(), nn.Linear(12, 128))
        if m == "atoms":
            self.atoms = nn.Parameter(t.randn(2, 128) * 0.04)

    def forward(self, x, ix):
        m = self.m
        if m == "private":
            return apply(x, self.w[ix])
        if m == "tied":
            return apply(x, self.w)
        d = self.code[idx[ix]].sum(1)
        if m in ("mlp", "atoms"):
            delta = self.net(d) if m == "mlp" else d @ self.atoms
            return apply(x, self.w + delta.reshape(-1, 2, 8, 8))
        d = d[:, None]
        a, b = self.w[0]
        h = x @ a
        if m in ("gain", "film"):
            g = d[:, :, :4].repeat_interleave(2, -1)
            bias = d[:, :, 4:].repeat_interleave(2, -1) if m == "film" else 0
            return gelu(h * (1 + g) + bias) @ b
        return pair(gelu(pair(h, d, m)), d, m, True) @ b


def pack(model):
    return (
        bytes([1, MODES.index(model.m)])
        + nn.utils.parameters_to_vector(model.parameters())
        .detach()
        .numpy()
        .astype("<f4")
        .tobytes()
    )


def restore(p):
    model = Model(MODES[p[1]])
    nn.utils.vector_to_parameters(
        t.from_numpy(np.frombuffer(p, "<f4", offset=2).copy()), model.parameters()
    )
    return model


def run(stage):
    dev = stage == "development"
    rows = []
    for seed in [594] if dev else [59401, 59402, 59403]:
        a, b, x, y = world(seed)
        for m in MODES:
            t.manual_seed(seed + 1000)
            model = Model(m)
            opt = t.optim.Adam(model.parameters(), lr=0.02)
            start = time.perf_counter()
            for _ in range(500):
                opt.zero_grad()
                loss = (model(a, seen) - b).square().mean()
                loss.backward()
                opt.step()
            fit = time.perf_counter() - start
            with t.no_grad():
                p = pack(model)
                f = restore(p)
                z = f(x, slice(None))
                t.testing.assert_close(z, model(x, slice(None)), rtol=0, atol=0)
                start = time.perf_counter()
                for _ in range(100):
                    f(x, slice(None))
                us = (time.perf_counter() - start) * 1e6 / 409600
                errors = [
                    float(t.linalg.norm((z - y)[j]) / t.linalg.norm(y[j]))
                    for j in (seen, ~seen)
                ]
                rows.append(
                    dict(
                        seed=seed,
                        mode=m,
                        bytes=len(p),
                        examples=1536,
                        steps=500,
                        test=4096,
                        mac_input=128,
                        generator_mac_context=dict(mlp=1584, atoms=256).get(m, 0),
                        pair_ops_input=8 if m in ("mixing", "mirror") else 0,
                        fit_s=fit,
                        us=us,
                        seen=errors[0],
                        held=errors[1],
                        sha256=hashlib.sha256(p).hexdigest(),
                    )
                )
                print(m, len(p), errors, flush=True)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)


if __name__ == "__main__":
    run(sys.argv[1])
