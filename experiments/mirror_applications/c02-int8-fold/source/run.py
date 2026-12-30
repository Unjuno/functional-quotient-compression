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


class View(nn.Module):
    def __init__(self, f, m):
        super().__init__()
        self.f = f
        if m in ("rotate", "both"):
            self.theta = nn.Parameter(torch.zeros(2))
        if m == "gain1":
            self.g = nn.Parameter(torch.ones(16))
        if m in ("rank1", "rank2", "both", "gain1"):
            r = 2 if m == "rank2" else 1
            self.a = nn.Parameter(torch.randn(16, r) * 0.1)
            self.b = nn.Parameter(torch.zeros(r, 16))

    def forward(self, x):
        y = (
            rotate(self.f(rotate(x, self.theta[0])), self.theta[1])
            if hasattr(self, "theta")
            else self.f(x)
        )
        if hasattr(self, "g"):
            y = y * self.g
        return y + (x @ self.a) @ self.b if hasattr(self, "a") else y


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
    if m != "independent":
        base = f.transformer.h[0].mlp
        for b in f.transformer.h:
            b.mlp = View(base, m)
    return f


def serialize(f, m, alpha, quant):
    meta = []
    parts = []
    for name, a in f.named_parameters():
        v = a.detach()
        q = quant and v.ndim == 2
        meta.append([name, list(v.shape), q])
        if q:
            s = v.abs().max().clamp_min(1e-10) / 127
            parts.append(s.numpy().tobytes())
            v = (v / s).round().to(torch.int8)
        parts.append(v.numpy().tobytes())
    h = json.dumps([m, alpha, meta]).encode()
    assert len(h) <= 2048
    return h.ljust(2048) + b"".join(parts)


def restore(raw):
    m, alpha, meta = json.loads(raw[:2048])
    f = make(m, len(alpha)).eval().requires_grad_(False)
    i = 2048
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


def fold(f):
    for b in f.transformer.h:
        v = b.mlp
        a = copy.deepcopy(v.f)
        u, w = [rotate(torch.eye(16), t) for t in v.theta]
        a.c_fc.weight.copy_(a.c_fc.weight @ u.T)
        a.c_proj.weight.copy_(w.T @ a.c_proj.weight)
        b.mlp = a
    return f


def run(seed, dev, p):
    raw = Path("/tmp/ma890.txt").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
    )
    alpha = sorted(set(raw))
    x = torch.tensor([alpha.index(a) for a in raw])
    train = x[: len(x) * 8 // 10].unfold(0, 33, 1)
    test = train if dev else x[len(x) * 8 // 10 : len(x) * 9 // 10].unfold(0, 33, 1)
    torch.manual_seed(seed)
    t = test[torch.randint(len(test), (8 if dev else 256,))]
    batches = torch.randint(len(train), (5 if dev else 300, 16))
    for m in p["controls"]:
        torch.manual_seed(seed + 100)
        f = make(m, len(alpha))
        opt = torch.optim.AdamW(f.parameters(), lr=0.005)
        start = time.perf_counter()
        for i in batches:
            b = train[i]
            loss = f(b[:, :32], b[:, 1:].contiguous())[1]
            opt.zero_grad()
            loss.backward()
            opt.step()
        fit = time.perf_counter() - start
        for q in [False, True]:
            raw = serialize(f, m, alpha, q)
            start = time.perf_counter()
            g = restore(raw)
            load_s = time.perf_counter() - start
            a = t[:, :32]
            ref = g(a)[0]
            for folded in [False, True] if m == "rotate" else [False]:
                cost = 0.0
                if folded:
                    start = time.perf_counter()
                    g = fold(g)
                    cost = time.perf_counter() - start
                diff = float((g(a)[0] - ref).abs().max())
                assert diff < 1e-4
                loss = g(a, t[:, 1:].contiguous())[1].item()
                g(a[:32])
                times = []
                for _ in range(31):
                    start = time.perf_counter()
                    g(a[:32])
                    times.append(time.perf_counter() - start)
                yield dict(
                    seed=seed,
                    mode=("fold" if folded else m) + ("8" if q else "32"),
                    nll=loss,
                    model=len(raw),
                    ram=sum(z.numel() * 4 for z in g.parameters()),
                    diff=diff,
                    fit_s=fit,
                    load_s=load_s,
                    fold_s=cost,
                    eval_s=statistics.median(times),
                    sha=hashlib.sha256(raw).hexdigest(),
                )


if __name__ == "__main__":
    p = json.loads(Path("PROTOCOL.json").read_text())
    stage = sys.argv[1]
    rows = [r for seed in p[stage] for r in run(seed, stage == "development", p)]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
