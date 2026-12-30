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
        if mode in ("widebias", "wideprex", "widepost"):
            self.where = mode
            self.shift = nn.Parameter(torch.zeros(2, 8))
        if mode in ("widepair", "widerand"):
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
        if hasattr(self, "shift"):
            if self.where == "wideprex":
                return self.bank(x + self.shift.flatten())
            if self.where == "widepost":
                return self.bank(x) + self.shift.flatten()
            a, b = self.shift.repeat_interleave(2, dim=1)
            return self.bank(x + a) + b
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
            not name.endswith((".angles", ".pair", ".shift"))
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


import os, struct


def corpus_names():
    return ["pg84", "pg1661", "pg2701", "pg11", "pg1342", "shake890"]


def data(seed, dev, validation=False):
    texts = []
    for name, h, start, end in [
        (
            "pg84",
            "2b97b7f8aad508649481d8dd4f6b54f9b965ddb3ba634e9151c815f537b49e42",
            28,
            7390,
        ),
        (
            "pg1661",
            "922e2a12ccb43a4c9544c260b2166c6ad2097aeb5957faeee113f173bb857cd0",
            27,
            11959,
        ),
        (
            "pg2701",
            "b5e88b71a1cda068e9ab1d94344c9d932338ba6da1a66def97a1aecd9cfcc87d",
            27,
            21980,
        ),
    ]:
        raw = (Path(os.environ["BOOKS"]) / (name + ".txt")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == h
        texts.append(b"\n".join(raw.splitlines()[start:end]))

    for name, h, start, end in [
        (
            "pg11",
            "01b38ea4c710a84bc18d0bd41271a5a1a92b94e97b2812f4dece97d4a694725e",
            27,
            3411,
        ),
        (
            "pg1342",
            "db9ada266958b1876bb95abedc2e9531813daafcb2ff9c6cf1218d1bfe856883",
            29,
            14566,
        ),
    ]:
        raw = (Path(os.environ["BOOKS"]) / (name + ".txt")).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == h
        texts.append(b"\n".join(raw.splitlines()[start:end]))
    raw = (Path(os.environ["BOOKS"]) / "shake890").read_bytes()
    assert (
        hashlib.sha256(raw).hexdigest()
        == "86c4e6aa9db7c042ec79f339dcb96d42b0075e16b8fc2e86bf0ca57e2dc565ed"
    )
    texts.append(raw)
    alpha = sorted(set(b"".join(texts)))
    lut = torch.zeros(256, dtype=torch.long)
    lut[alpha] = torch.arange(len(alpha))
    gen = torch.Generator().manual_seed(seed)
    out = []
    valid = []
    vg = torch.Generator().manual_seed(seed + 3000)
    for t in texts:
        x = lut[torch.frombuffer(bytearray(t), dtype=torch.uint8).long()]
        a, b = len(x) * 8 // 10, len(x) * 9 // 10

        pool = x[:a] if dev else x[a:b]
        valid.append(
            pool.unfold(0, 289, 1)[
                torch.randint(len(pool) - 288, (8 if dev else 128,), generator=vg)
            ]
        )

        def draw(z, *shape):
            return z.unfold(0, 33, 1)[torch.randint(len(z) - 32, shape, generator=gen)]

        out.append(
            (
                draw(x[:a], 4 if dev else 500, 8),
                draw(x[:a], 3 if dev else 99, 16),
                x[:a].unfold(0, 289, 32)[:8] if dev else x[b:].unfold(0, 289, 32),
            )
        )
    return valid if validation else (alpha, out)


def encode(part, m, bits):
    x = torch.frombuffer(bytearray(part), dtype=torch.float32) - float(m != "wideprex")
    limit = 2 ** (bits - 1) - 1
    scale = x.abs().max().clamp_min(1e-12) / limit
    q = (x / scale).round().clamp(-limit, limit).long() + limit
    packed = (q.view(-1, 8 // bits) << (bits * torch.arange(8 // bits))).sum(1)
    return struct.pack("<f", scale.item()) + bytes(packed.tolist())


def decode(part, m, bits):
    scale = struct.unpack("<f", part[:4])[0]
    q = torch.tensor(list(part[4:]))[:, None] >> (bits * torch.arange(8 // bits))
    q = (q.flatten() & ((1 << bits) - 1)) - (2 ** (bits - 1) - 1)
    return (q * scale + float(m != "wideprex")).numpy().tobytes()


def packet(m, base, parts):
    h = json.dumps([m, corpus_names(), len(base), list(map(len, parts))]).encode()
    return struct.pack("<I", len(h)) + h + base + b"".join(parts)


def unpack(raw, d):
    i = 4 + struct.unpack("<I", raw[:4])[0]
    m, names, n, sizes = json.loads(raw[4:i])
    assert names == corpus_names() and i + n + sum(sizes) == len(raw)
    base = raw[i : i + n]
    if not sizes:
        return restore(base)
    if len(sizes) == 1:
        d = 0
    j = i + n + sum(sizes[:d])
    part = raw[j : j + sizes[d]]
    if m == "full":
        return restore(part)
    if "@" in m:
        m, bits = m.split("@")
        part = decode(part, m, int(bits))
    b = restore(base)
    f = make(m, b.config.vocab_size).eval().requires_grad_(False)
    keys = f.load_state_dict(b.state_dict(), strict=False).missing_keys
    v = torch.frombuffer(bytearray(part), dtype=torch.float32)
    assert len(keys) == 2 and len(v) == 32
    for k, z in zip(keys, v.chunk(2)):
        dict(f.named_parameters())[k].copy_(z.view(2, 8))
    return f


def loss(f, b):
    return f(b[:, :32], b[:, 1:].contiguous())[1]


def fit(f, batches):
    opt = torch.optim.AdamW(
        [v for v in f.parameters() if v.requires_grad], lr=0.005, weight_decay=0
    )
    for b in batches:
        opt.zero_grad()
        loss(f, b).backward()
        opt.step()


def coupled(base, m, n):
    common = restore(base).train().requires_grad_(True)
    models = []
    for _ in range(3):
        g = make(m, n)
        for key, param in common.named_parameters():
            path, attr = key.rsplit(".", 1)
            setattr(g.get_submodule(path), attr, param)
        # nanoGPT's output head must remain tied after token embedding replacement.
        g.lm_head.weight = g.transformer.wte.weight
        models.append(g)
    return common, nn.ModuleList(models)


def swaps(seed, n):
    assert n % 3 == 0
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed + 700)) % 3


def train(job):
    seed, dev, modes = job
    alpha, books = data(seed, dev)
    torch.manual_seed(seed + 100)
    start = time.perf_counter()
    f = make("wide", len(alpha))
    fit(f, torch.cat([b[0] for b in books], 1))
    base = serialize(f, "wide", alpha, True)
    common = time.perf_counter() - start
    out = []
    for m in modes:
        start = time.perf_counter()
        parts = []
        core = base
        if m == "joint":
            g = restore(base).train().requires_grad_(True)
            fit(g, torch.stack([b[1] for b in books], 1).flatten(0, 1))
            core = serialize(g, "wide", alpha, True)
        elif m in (
            "wideangles",
            "widepair",
            "widebias",
            "widerand",
            "wideprex",
            "widepost",
        ):
            common_model, models = coupled(base, m, len(alpha))
            opt = torch.optim.AdamW(models.parameters(), lr=0.005, weight_decay=0)
            mask = swaps(seed, len(books[0][1]))
            for i, pair in enumerate(zip(*(b[1] for b in books))):
                for d, b in enumerate(pair):
                    g = models[(d + int(mask[i])) % 3 if m == "widerand" else d]
                    opt.zero_grad(set_to_none=True)
                    loss(g, b).backward()
                    opt.step()
            core = serialize(common_model, "wide", alpha, True)
            for g in models:
                parts.append(
                    b"".join(
                        v.detach().numpy().tobytes()
                        for k, v in g.named_parameters()
                        if k.endswith((".angles", ".pair", ".shift"))
                    )
                )
        elif m != "wide":
            for _, b, _ in books:
                g = make(m, len(alpha))
                keys = g.load_state_dict(
                    restore(base).state_dict(), strict=False
                ).missing_keys
                for k, v in g.named_parameters():
                    v.requires_grad_(k in keys or m == "full")
                fit(g, b)
                parts.append(
                    serialize(g, m, alpha, True)
                    if m == "full"
                    else b"".join(
                        dict(g.named_parameters())[k].detach().numpy().tobytes()
                        for k in keys
                    )
                )
            if m == "full":
                core = b""
        if m in ("widepair", "wideprex", "widerand"):
            fit_end = time.perf_counter()
            for bits in [4]:
                t = time.perf_counter()
                name = m + "@" + str(bits)
                raw = packet(name, core, [encode(a, m, bits) for a in parts])
                out.append(
                    (
                        seed,
                        name,
                        raw,
                        common + fit_end - start + time.perf_counter() - t,
                    )
                )
            if m != "widerand":
                t = time.perf_counter()
                pooled = torch.stack(
                    [torch.frombuffer(bytearray(a), dtype=torch.float32) for a in parts]
                ).mean(0)
                raw = packet(name, core, [encode(pooled.numpy().tobytes(), m, 4)])
                out.append(
                    (
                        seed,
                        m + "-mean",
                        raw,
                        common + fit_end - start + time.perf_counter() - t,
                    )
                )
                t = time.perf_counter()
                raw = packet("joint", core, [])
                out.append(
                    (
                        seed,
                        m + "-off",
                        raw,
                        common + fit_end - start + time.perf_counter() - t,
                    )
                )
            continue
        raw = packet(m, core, parts)
        out.append((seed, m, raw, common + time.perf_counter() - start))
    return out


def selector(books, n):
    counts = (
        torch.stack(
            [torch.bincount(b[0][:, :, :32].flatten(), minlength=n) for b in books]
        )
        + 1
    )
    return (
        (8 * (counts / counts.sum(1, keepdim=True)).log())
        .round()
        .clamp(-127, 0)
        .to(torch.int8)
    )


def route(table, x):
    return table[:, x].sum(2).argmax(0)


def dispatch(models, table, prefix, x, targets=None):
    ids = route(table, prefix)
    y = None
    for d, g in enumerate(models):
        k = torch.where(ids == d)[0]
        if len(k):
            z = g(x[k], None if targets is None else targets[k])[0]
            if y is None:
                y = z.new_empty((len(x), *z.shape[1:]))
            y[k] = z
    return y, ids


def correction(table, prefix):
    ids = route(table, prefix)
    scores = table.float() / 8
    return (scores[ids] - scores.mean(0))[:, None, :], ids


def calibrated(model, table, prefix, x, scale, targets=None):
    if isinstance(model, list):
        y, ids = dispatch(model, table, prefix, x, targets)
        scores = table.float() / 8
        return y + scale * (scores[ids] - scores.mean(0))[:, None, :], ids
    bias, ids = correction(table, prefix)
    return model(x, targets)[0] + scale * bias, ids


def tune(model, table, valid):
    weights = [0, 0.125, 0.25, 0.5, 1.0]
    losses = [0.0] * len(weights)
    for w in valid:
        t = w[:, 256:]
        target = t[:, 1:].contiguous()
        y = calibrated(model, table, w[:, :256], t[:, :32], 0, target)[0]
        bias, _ = correction(table, w[:, :256])
        for i, z in enumerate(weights):
            losses[i] += nn.functional.cross_entropy(
                (y + z * bias).flatten(0, 1), target.flatten()
            ).item()
    return weights[losses.index(min(losses))]


class Batched(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.bank = layers[0].bank
        self.gain = hasattr(layers[0], "pair")
        if self.gain:
            codes = torch.stack([l.pair for l in layers]).repeat_interleave(2, dim=2)
        else:
            codes = torch.stack([l.shift.flatten() for l in layers])
        self.register_buffer("codes", codes)

    def forward(self, x):
        c = self.codes[self.ids]
        if self.gain:
            return self.bank(x * c[:, 0, None, :]) * c[:, 1, None, :]
        return self.bank(x + c[:, None, :])


def vectorize(models):
    g = copy.deepcopy(models[0])
    for i, b in enumerate(g.transformer.h):
        b.mlp = Batched([model.transformer.h[i].mlp for model in models])
    return g


def forward(item, prefix, x, target=None, override=None, output=None):
    model, table, weight, vector = item
    if not vector and output is None:
        return calibrated(model, table, prefix, x, weight, target)[0]
    bias, ids = correction(table, prefix)
    if output is not None:
        scores = table.float() / 8
        bias = (scores[output] - scores.mean(0))[:, None, :]
    for block in model.transformer.h if vector else []:
        block.mlp.ids = ids if override is None else override
    return model(x, target)[0] + weight * bias


def restore_core(raw):
    i = 4 + struct.unpack("<I", raw[:4])[0]
    n = json.loads(raw[4:i])[2]
    return restore(raw[i : i + n])


def addresses(name, labels):
    return (
        labels if name in ("hidden", "both") else None,
        labels if name in ("output", "both", "joint-true") else None,
    )


def features(books, n, k):
    counts = []
    for train, _, _ in books:
        ids = train[:, :, :31] * n + train[:, :, 1:32]
        counts.append(torch.bincount(ids.flatten(), minlength=n * n).view(n, n))
    c = torch.stack(counts)
    a = c.float() + 1
    score = (
        (
            a
            * a.sum((1, 2), keepdim=True)
            / (a.sum(1, keepdim=True) * a.sum(2, keepdim=True))
        )
        .log()
        .flatten(1)
    )
    score -= score.mean(0)
    rank = c.sum(0).flatten() * score.var(0)
    idx = rank.argsort(descending=True, stable=True)[:k]
    assert n * n < 65536
    return (
        struct.pack("<H", k)
        + struct.pack("<" + "H" * k, *idx.tolist())
        + (score[:, idx] * 8).round().clamp(-127, 127).to(torch.int8).numpy().tobytes()
    )


def load_features(raw, n):
    k = struct.unpack("<H", raw[:2])[0]
    idx = list(struct.unpack("<" + "H" * k, raw[2 : 2 + 2 * k]))
    out = torch.zeros(3, n * n, dtype=torch.int8)
    out[:, idx] = torch.frombuffer(bytearray(raw[2 + 2 * k :]), dtype=torch.int8).view(
        3, k
    )
    return out


def bias_for(table, prefix, extra, temp, gate=False):
    logits = table[:, prefix].sum(2)
    if extra is not None:
        ids = prefix[:, :-1] * table.size(1) + prefix[:, 1:]
        logits += extra[:, ids].sum(2)
    d = logits.argmax(0)
    scores = table.float() / 8
    if gate:
        prob = (logits.T.float() / (8 * temp)).softmax(1)
        factor = (3 * prob.amax(1, keepdim=True) - 1) / 2
        return ((scores[d] - scores.mean(0)) * factor)[:, None, :], d
    vec = (logits.T.float() / (8 * temp)).softmax(1) @ scores if temp else scores[d]
    return (vec - scores.mean(0))[:, None, :], d


def predict(item, prefix, x, target=None):
    model, table, scale, extra, temp, gate = item
    if table is None:
        return model(x, target)[0], None
    bias, d = bias_for(table, prefix, extra, temp, gate)
    return model(x, target)[0] + scale * bias, d


def calibrate(model, table, valid, extra, soft, gate):
    grid = {
        (t, w): 0.0
        for t in ([0.5, 1, 2, 4, 8] if soft else [0])
        for w in [0, 0.125, 0.25, 0.5, 1.0]
    }
    for v in valid:
        target = v[:, 257:].contiguous()
        y = model(v[:, 256:288], target)[0]
        for t, w in grid:
            bias, _ = bias_for(table, v[:, :256], extra, t, gate)
            grid[t, w] += nn.functional.cross_entropy(
                (y + w * bias).flatten(0, 1), target.flatten()
            ).item()
    best = min(grid, key=grid.get)
    return (*best, grid[best])


def matchings(ids):
    if not ids:
        yield []
        return
    for j in range(1, len(ids)):
        for rest in matchings(ids[1:j] + ids[j + 1 :]):
            yield [(ids[0], ids[j])] + rest


def pooled(books, pairs):
    return [(torch.cat([books[i][0], books[j][0]], 1), None, None) for i, j in pairs]


def pack4(table):
    q = ((table.float() - table.float().mean(0)) / 2).round().clamp(
        -8, 7
    ).long().flatten() + 8
    return (q[::2] + 16 * q[1::2]).byte().numpy().tobytes()


def read4(raw, n):
    x = torch.frombuffer(bytearray(raw), dtype=torch.uint8)
    return (torch.stack([x % 16, x // 16], 1).view(6, n).to(torch.int8) - 8) * 2


def weights(books, n):
    return 1 + sum(
        torch.bincount(b[0][:, :, :32].flatten(), minlength=n) for b in books
    )


def distortion(tab, recon, w):
    x = tab.float() - tab.float().mean(0)
    return float(((x - recon.float()).square().mean(0) * w).sum() / w.sum() / 64)


def packmix(table, random_seed=None, w=None, frequency=None):
    n = table.size(1)
    x = table.float() - table.float().mean(0)
    order = (
        x.var(0).argsort(descending=True, stable=True)
        if random_seed is None
        else torch.randperm(n, generator=torch.Generator().manual_seed(random_seed))
    )
    if w is not None:
        e3 = (x - 4 * (x / 4).round().clamp(-4, 3)).square()
        e5 = (x - x.round().clamp(-16, 15)).square()
        order = ((e3 - e5).sum(0) * w).argsort(descending=True, stable=True)
    if frequency is not None:
        order = frequency.argsort(descending=True, stable=True)
    mask = sum(1 << j for j in order[: 5 * n // 12].tolist())
    word = mask
    offset = n
    for j in range(n):
        bits, step = (5, 1) if mask >> j & 1 else (3, 4)
        half = 1 << (bits - 1)
        for v in (x[:, j] / step).round().long().clamp(-half, half - 1).tolist():
            word |= (v + half) << offset
            offset += bits
    assert offset <= 24 * n
    return word.to_bytes(3 * n, "little")


def readmix(raw, n):
    assert len(raw) == 3 * n
    word = int.from_bytes(raw, "little")
    mask = word & ((1 << n) - 1)
    assert mask.bit_count() == 5 * n // 12
    word >>= n
    vals = []
    for j in range(n):
        bits, step = (5, 1) if mask >> j & 1 else (3, 4)
        col = []
        for _ in range(6):
            col.append(((word & ((1 << bits) - 1)) - (1 << (bits - 1))) * step)
            word >>= bits
        vals.append(col)
    assert not word
    return torch.tensor(vals, dtype=torch.int8).T.contiguous()


def evaluate(group, dev):
    seed = group[0][0]
    alpha, books = data(seed, dev)
    valid = data(seed, dev, True)
    count = min(len(b[2]) for b in books)
    windows = torch.stack([b[2][:count] for b in books], 1).flatten(0, 1)
    items = {}
    rows = {}
    for _, m, raw, elapsed in group:
        if m != "joint" and not m.endswith("@4"):
            continue
        for name in (
            "frequency",
            "error",
            "soft6",
            "q4six",
            "mixed",
            "random",
            "weighted",
        ):
            t = time.perf_counter()
            n = len(alpha)
            model = unpack(raw, 0)
            if name == "none":
                temp = weight = 0
                table = None
                blob = raw
                assignment = []
            else:
                candidates = (
                    list(matchings(list(range(6)))) if name == "pooled3" else [None]
                )
                best = float("inf")
                for pairs in candidates:
                    tab = selector(pooled(books, pairs) if pairs else books, n)
                    if name == "q4six":
                        packed = pack4(tab)
                        tab = read4(packed, n)
                    if name in ("mixed", "random", "weighted", "frequency", "error"):
                        packed = packmix(
                            tab,
                            seed + 910 if name == "random" else None,
                            weights(books, n)
                            if name == "weighted"
                            else torch.ones(n)
                            if name == "error"
                            else None,
                            weights(books, n) if name == "frequency" else None,
                        )
                        tab = readmix(packed, n)
                    tt, ww, val = calibrate(
                        model, tab, valid, None, name != "hard6", False
                    )
                    if val < best:
                        temp, weight, table, best, assignment = tt, ww, tab, val, pairs
                blob = (
                    struct.pack(
                        "<4sHHHff",
                        b"MIX1"
                        if name in ("mixed", "random", "weighted", "frequency", "error")
                        else b"Q4S1"
                        if name == "q4six"
                        else b"UNI2",
                        256,
                        n,
                        len(table),
                        temp,
                        weight,
                    )
                    + (
                        packed
                        if name
                        in (
                            "q4six",
                            "mixed",
                            "random",
                            "weighted",
                            "frequency",
                            "error",
                        )
                        else table.numpy().tobytes()
                    )
                    + raw
                )
                _, _, n, num, temp, weight = struct.unpack("<4sHHHff", blob[:18])
                table = (
                    readmix(blob[18 : 18 + 3 * n], n)
                    if blob[:4] == b"MIX1"
                    else read4(blob[18 : 18 + 3 * n], n)
                    if blob[:4] == b"Q4S1"
                    else torch.frombuffer(
                        bytearray(blob[18 : 18 + n * num]), dtype=torch.int8
                    ).view(num, n)
                )
            core = blob[-len(raw) :]
            items[name] = (unpack(core, 0), table, weight, None, temp, False)
            rows[name] = dict(
                seed=seed,
                mode=name,
                model=len(blob),
                sha=hashlib.sha256(blob).hexdigest(),
                base_sha=hashlib.sha256(core).hexdigest(),
                fit_s=elapsed + time.perf_counter() - t,
                scale=weight,
                temp=temp,
                assignment=str(assignment),
                distortion=distortion(selector(books, n), table, weights(books, n))
                if name
                in ("weighted", "q4six", "mixed", "random", "frequency", "error")
                else -1,
                nll=0.0,
            )
    for d, (_, _, domain) in enumerate(books):
        for name, item in items.items():
            row = rows[name]
            score = 0.0
            correct = 0
            for w in domain.split(32):
                target = w[:, 257:].contiguous()
                y, ids = predict(item, w[:, :256], w[:, 256:288], target)
                score += nn.functional.cross_entropy(
                    y.flatten(0, 1), target.flatten()
                ).item() * len(w)
            row["book" + str(d)] = score / len(domain)
            row["nll"] += score / len(domain) / 6
    for size in (1, 32):
        timings = {k: [] for k in items}
        names = list(items)
        for i in range(56):
            w = windows[(torch.arange(size) + i * 17) % len(windows)]
            prefix = w[:, :256]
            x = w[:, 256:288]
            j = i % len(names)
            for k in names[j:] + names[:j]:
                t = time.perf_counter()
                predict(items[k], prefix, x)
                if i >= 5:
                    timings[k].append(time.perf_counter() - t)
        for k, v in timings.items():
            rows[k]["eval_s" if size == 32 else "single_s"] = statistics.median(v)
            rows[k]["p95_" + str(size)] = sorted(v)[48]
    return list(rows.values())


if __name__ == "__main__":
    from concurrent.futures import ProcessPoolExecutor

    p = json.load(open("PROTOCOL.json"))
    stage = sys.argv[1]
    dev = stage == "development"
    rows = []
    for dataset in ["six"]:
        os.environ["SET"] = dataset
        with ProcessPoolExecutor(3) as pool:
            packs = list(pool.map(train, [(s, dev, p["controls"]) for s in p[stage]]))
        for group in packs:
            for row in evaluate(group, dev):
                rows.append(row)
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
