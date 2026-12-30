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
    h = json.dumps(
        [m, ["pg84", "pg1661", "pg2701"], len(base), list(map(len, parts))]
    ).encode()
    return struct.pack("<I", len(h)) + h + base + b"".join(parts)


def unpack(raw, d):
    i = 4 + struct.unpack("<I", raw[:4])[0]
    m, names, n, sizes = json.loads(raw[4:i])
    assert names == ["pg84", "pg1661", "pg2701"] and i + n + sum(sizes) == len(raw)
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
        start = time.perf_counter()
        table = selector(books, len(alpha))
        models = [unpack(raw, d) for d in range(3)]
        weight = tune(models[0] if m == "joint" else models, table, valid)
        payload = (
            struct.pack("<4sHH", b"LOG1", 256, len(alpha))
            + table.numpy().tobytes()
            + raw
            + struct.pack("<f", weight)
        )
        fit = elapsed + time.perf_counter() - start
        tag, length, n = struct.unpack("<4sHH", payload[:8])
        assert tag == b"LOG1" and length == 256
        table = torch.frombuffer(
            bytearray(payload[8 : 8 + 3 * n]), dtype=torch.int8
        ).view(3, n)
        models = [unpack(payload[8 + 3 * n : -4], d) for d in range(3)]
        weight = struct.unpack("<f", payload[-4:])[0]
        if m != "joint":
            identity = restore_core(payload[8 + 3 * n : -4])
        for name, model, vector in (
            [("joint", models[0], False)]
            if m == "joint"
            else [
                (m + "-group", models, False),
                (m + "-batch", vectorize(models), True),
            ]
        ):
            items[name] = (model, table, weight, vector)
            rows[name] = dict(
                seed=seed,
                mode=name,
                model=len(payload),
                sha=hashlib.sha256(payload).hexdigest(),
                fit_s=fit,
                scale=weight,
                max_diff=0.0,
                nll=0.0,
            )
    key = "widepair@4-batch"
    items["joint-true"] = items["joint"]
    rows["joint-true"] = dict(rows["joint"], mode="joint-true")
    for name in ["hidden", "output", "both", "identity"]:
        items[name] = items[key]
        rows[name] = dict(rows[key], mode=name)
    for d, (label, (_, _, domain)) in enumerate(
        zip(["frankenstein", "holmes", "moby"], books)
    ):
        acc = (route(table, domain[:, :256]) == d).float().mean().item()
        for row in rows.values():
            row[label + "_accuracy"] = acc
        initial = {k: r["nll"] for k, r in rows.items()}
        for w in domain.split(32):
            prefix = w[:, :256]
            x = w[:, 256:288]
            target = w[:, 257:].contiguous()
            outputs = {}
            for name, item in items.items():
                if name == "identity":
                    bias, _ = correction(item[1], prefix)
                    y = identity(x, target)[0] + item[2] * bias
                else:
                    y = forward(
                        item,
                        prefix,
                        x,
                        target,
                        *addresses(name, torch.full((len(w),), d)),
                    )
                outputs[name] = y
                row = rows[name]
                row["nll"] += (
                    nn.functional.cross_entropy(
                        y.flatten(0, 1), target.flatten()
                    ).item()
                    * len(w)
                    / len(domain)
                    / 3
                )
                if name.endswith("-batch"):
                    row["max_diff"] = max(
                        row["max_diff"],
                        (y - outputs[name.replace("-batch", "-group")])
                        .abs()
                        .max()
                        .item(),
                    )
        for k, r in rows.items():
            r[label] = 3 * (r["nll"] - initial[k])
            r[label + "_targets"] = 32 * len(domain)
            r[label + "_sha"] = hashlib.sha256(
                domain[:, 257:].numpy().tobytes()
            ).hexdigest()
    for size in (1, 32):
        timings = {k: [] for k in items}
        names = list(items)
        for i in range(56):
            w = windows[(torch.arange(size) + i * 17) % len(windows)]
            prefix = w[:, :256]
            x = w[:, 256:288]
            j = i % len(names)
            for k in names[j:] + names[:j]:
                labels = ((torch.arange(size) + i * 17) % len(windows)) % 3
                ids, out_ids = addresses(k, labels)
                t = time.perf_counter()
                if k == "identity":
                    bias, _ = correction(items[k][1], prefix)
                    identity(x)[0] + items[k][2] * bias
                else:
                    forward(items[k], prefix, x, override=ids, output=out_ids)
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
    with ProcessPoolExecutor(3) as pool:
        packs = list(pool.map(train, [(s, dev, p["controls"]) for s in p[stage]]))
    rows = [row for group in packs for row in evaluate(group, dev)]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
