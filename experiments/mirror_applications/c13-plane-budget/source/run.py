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


def distributed(x, t):
    a, b = x[..., 0::2], x[..., 1::2]
    c, s = t.cos(), t.sin()
    return torch.stack((a * c - b * s, b * c + a * s), dim=-1).flatten(-2)


class Shared(nn.Module):
    def __init__(self, bank, mode):
        super().__init__()
        self.bank = bank
        if mode == "widepair":
            self.pair = nn.Parameter(torch.ones(2, 8))
        if mode == "wideangles":
            self.angles = nn.Parameter(torch.zeros(2, 8))
        if mode == "widegain":
            self.g = nn.Parameter(torch.ones(2))
        if mode in ("widerotate", "wideall"):
            self.rot = distributed if mode == "wideall" else rotate
            self.t = nn.Parameter(torch.zeros(2))

    def forward(self, x):
        if hasattr(self, "angles"):
            return distributed(
                self.bank(distributed(x, self.angles[0])), self.angles[1]
            )
        if hasattr(self, "pair"):
            g = self.pair.repeat_interleave(2, dim=1)
            return self.bank(x * g[0]) * g[1]
        if hasattr(self, "g"):
            return self.bank(x * self.g[0]) * self.g[1]
        if hasattr(self, "t"):
            return self.rot(self.bank(self.rot(x, self.t[0])), self.t[1])
        return self.bank(x)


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
    if m.startswith("wide") or m == "full":
        bank = nn.Sequential(
            nn.Linear(16, 128, bias=False), nn.GELU(), nn.Linear(128, 16, bias=False)
        )
        nn.init.normal_(bank[0].weight, std=0.02)
        nn.init.normal_(bank[2].weight, std=0.01)
        for b in f.transformer.h:
            b.mlp = Shared(bank, m)
        return f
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
        q = (
            not name.endswith((".angles", ".pair"))
            and quant
            and v.ndim >= 2
            and v.numel() >= 16
        )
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


def samples(seed, dev):
    raw = corpus()
    alpha = sorted(set(raw))
    x = torch.tensor([alpha.index(a) for a in raw])
    a, b = len(x) * 8 // 10, len(x) * 9 // 10
    tr = x[:a].unfold(0, 33, 1)
    gen = torch.Generator().manual_seed(seed)

    def draw(z):
        pool = tr if dev else z.unfold(0, 33, 1)
        return pool[torch.randint(len(pool), (8 if dev else 256,), generator=gen)]

    return (
        alpha,
        tr,
        draw(x[a:b]),
        draw(x[b:]),
        torch.randint(
            len(tr),
            (5 if dev else 600, 16),
            generator=torch.Generator().manual_seed(seed + 200),
        ),
    )


def train(args):
    seed, dev, modes = args
    alpha, tr, _, _, batches = samples(seed, dev)
    torch.manual_seed(seed + 100)
    base = make("wide", len(alpha))
    split = 4 if dev else 500

    def fit(model, indices, opt):
        for i in indices:
            b = tr[i]
            opt.zero_grad()
            model(b[:, :32], b[:, 1:].contiguous())[1].backward()
            opt.step()

    start = time.perf_counter()
    fit(base, batches[:split], torch.optim.AdamW(base.parameters(), lr=0.005))
    raw = serialize(base, "wide", alpha, True)
    frozen = restore(raw)
    base_time = time.perf_counter() - start
    out = []
    for m in modes:
        start = time.perf_counter()
        f = make(m, len(alpha))
        state = f.load_state_dict(frozen.state_dict(), strict=False)
        assert not state.unexpected_keys
        trainable = [
            a
            for k, a in f.named_parameters()
            if a.requires_grad_(m == "full" or k in state.missing_keys).requires_grad
        ]
        count = sum(a.numel() for a in trainable)
        assert (
            count
            == {
                "wide": 0,
                "widegain": 4,
                "widerotate": 4,
                "wideall": 4,
                "wideangles": 32,
                "widepair": 32,
                "full": sum(a.numel() for a in f.parameters()),
            }[m]
        )
        with torch.no_grad():
            x = tr[batches[0], :32]
            assert torch.equal(f(x)[0], frozen(x)[0])
        if trainable:
            fit(
                f,
                batches[split:],
                torch.optim.AdamW(trainable, lr=0.005, weight_decay=0),
            )
        payload = serialize(f, m, alpha, True)
        g = restore(payload)
        if m != "full":
            assert all(
                torch.equal(dict(g.named_parameters())[k], v)
                for k, v in frozen.named_parameters()
            )
        out.append(
            (
                seed,
                m,
                len(batches),
                time.perf_counter() - start,
                payload,
                base_time,
                count,
                hashlib.sha256(raw).hexdigest(),
            )
        )
    return out


def loss(g, t):
    return g(t[:, :32], t[:, 1:].contiguous())[1].item()


def run(p, dev):
    from concurrent.futures import ProcessPoolExecutor

    jobs = [(s, dev, p["controls"]) for s in p["development" if dev else "fresh"]]
    with ProcessPoolExecutor(max_workers=3) as pool:
        banks = [a for batch in pool.map(train, jobs) for a in batch]
    for seed in sorted(set(a[0] for a in banks)):
        _, _, v, t, _ = samples(seed, dev)
        for step in sorted(set(a[2] for a in banks)):
            group = [a for a in banks if a[0] == seed and a[2] == step]
            scores = {m: loss(restore(raw), v) for _, m, _, _, raw, *_ in group}
            selected = min(
                (m for _, m, _, _, raw, *_ in group if len(raw) <= 13000),
                key=scores.get,
            )
            for _, m, _, fit, raw, base_time, count, base_hash in group:
                g = restore(raw)
                l = loss(g, t)
                minority = (
                    min(float(b.mlp.load.min()) for b in g.transformer.h)
                    if m in ("tie", "gain")
                    else 0.0
                )
                g(t[:32, :32])
                times = []
                for _ in range(31):
                    start = time.perf_counter()
                    g(t[:32, :32])
                    times.append(time.perf_counter() - start)
                yield dict(
                    seed=seed,
                    mode=m,
                    step=step,
                    selected=selected,
                    validation=scores[m],
                    nll=l,
                    minority=minority,
                    model=len(raw),
                    fit_s=fit + base_time,
                    base_s=base_time,
                    adapt_params=count,
                    base_sha=base_hash,
                    eval_s=statistics.median(times),
                    sha=hashlib.sha256(raw).hexdigest(),
                )


if __name__ == "__main__":
    p = json.loads(Path("PROTOCOL.json").read_text())
    stage = sys.argv[1]
    rows = list(run(p, stage == "development"))
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
