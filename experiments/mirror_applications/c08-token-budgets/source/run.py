import sys, copy, hashlib, json, csv, time, statistics
from pathlib import Path
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)


def rotate(x, t):
    a, b = x[..., :2].unbind(-1)
    c, s = t.cos(), t.sin()
    return torch.cat([torch.stack([a * c - b * s, b * c + a * s], -1), x[..., 2:]], -1)


class Dispatch(nn.Module):
    def __init__(self, bank, m):
        super().__init__()
        self.bank = bank
        self.router = nn.Linear(16, 2, bias=False)
        if m == "rotate":
            self.theta = nn.Parameter(torch.zeros(2, 2))
        if m == "gain":
            self.g = nn.Parameter(torch.ones(2, 2))
        if m == "rank1":
            self.a = nn.Parameter(torch.randn(2, 16, 1) * 0.1)
            self.b = nn.Parameter(torch.zeros(2, 1, 16))

    def forward(self, x):
        h = x.flatten(0, 1)
        if self.fixed:
            j = torch.arange(h.shape[0]) % 2
            p = torch.nn.functional.one_hot(j, 2).float() * 0.5
        else:
            p = self.router(h).softmax(1)
        j = p.argmax(1)
        self.route = j.detach()
        self.load = torch.stack([(j == i).float().mean() for i in range(2)])
        self.aux = 2 * (self.load * p.mean(0)).sum()
        y = torch.empty_like(h)
        for i, f in enumerate(self.bank):
            ids = torch.where(j == i)[0]
            a = h[ids]
            if hasattr(self, "theta"):
                v = rotate(f(rotate(a, self.theta[i, 0])), self.theta[i, 1])
            elif hasattr(self, "g"):
                v = f(a * self.g[i, 0]) * self.g[i, 1]
            elif hasattr(self, "a"):
                v = f(a) + (a @ self.a[i]) @ self.b[i]
            else:
                v = f(a)
            y[ids] = v * (2 * p[ids, i, None])
        return y.view_as(x)


def make(m, n):
    f = GPT(
        GPTConfig(
            block_size=32,
            vocab_size=n,
            n_layer=2,
            n_head=1,
            n_embd=16,
            bias=False,
            dropout=0.0,
        )
    )
    fixed = m.startswith("fixed")
    m = m.removeprefix("fixed")
    if m == "single":
        return f
    bank = nn.ModuleList([b.mlp for b in f.transformer.h])
    for i, b in enumerate(f.transformer.h):
        b.mlp = Dispatch(copy.deepcopy(bank) if m == "untied" else bank, m)
        with torch.no_grad():
            b.mlp.router.weight.copy_(
                torch.randn(
                    2,
                    16,
                    generator=torch.Generator().manual_seed(torch.initial_seed() + i),
                )
                * 0.15
            )
        b.mlp.fixed = fixed
        if fixed:
            del b.mlp.router
    return f


def serialize(f, m, alpha, quant):
    meta = []
    parts = []
    for name, a in f.named_parameters():
        v = a.detach()
        q = quant and v.ndim >= 2 and v.numel() >= 16
        meta.append([name, list(v.shape), q])
        if q:
            s = v.abs().max().clamp_min(1e-10) / 127
            parts.append(s.numpy().tobytes())
            v = (v / s).round().to(torch.int8)
        parts.append(v.numpy().tobytes())
    h = json.dumps([m, alpha, meta]).encode()
    assert len(h) <= 4096
    return h.ljust(4096) + b"".join(parts)


def restore(raw):
    m, alpha, meta = json.loads(raw[:4096])
    f = make(m, len(alpha)).eval().requires_grad_(False)
    i = 4096
    for (name, a), (key, shape, q) in zip(f.named_parameters(), meta, strict=True):
        assert name == key and list(a.shape) == shape
        s = 1.0
        if q:
            s = float(
                torch.frombuffer(bytearray(raw[i : i + 4]), dtype=torch.float32)[0]
            )
            i += 4
        j = i + a.numel() * (1 if q else 4)
        a.copy_(
            torch.frombuffer(
                bytearray(raw[i:j]), dtype=torch.int8 if q else torch.float32
            ).view_as(a)
            * s
        )
        i = j
    assert i == len(raw)
    return f


def corpus():
    raw = Path(__import__("os").environ["PRIDE"]).read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883"
    )
    return b"\n".join(raw.splitlines()[29:14566])


