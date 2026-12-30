import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def pack(*p):
    return json.dumps([list(u.shape) for u in p]).encode().ljust(128) + b"".join(
        u.numpy().tobytes() for u in p
    )


def load(raw):
    s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return [v.reshape(t) for t, v in zip(s, z.split([int(np.prod(t)) for t in s]))]


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


import os
from torch import nn


def net():
    return nn.Sequential(
        nn.Linear(16, 192),
        nn.Unflatten(1, (4, 6, 8)),
        nn.GELU(),
        nn.Conv2d(4, 32, 3, padding=1),
        nn.PixelShuffle(2),
        nn.GELU(),
        nn.Conv2d(8, 12, 3, padding=1),
        nn.PixelShuffle(2),
        nn.Sigmoid(),
    )


import zlib


def phase(m, t, z, p):
    if m == "sin":
        a = t[:, None] * torch.pi / 131 * 2 ** torch.arange(8)
        return torch.cat([a.sin(), a.cos()], 1)
    if m == "mirror":
        return z + p[t % 11]
    if m == "affine":
        return z * (1 + p[t % 11, :16]) + p[t % 11, 16:]
    if m == "joint":
        return z.view(-1, 11, 16)[torch.arange(len(t)), t % 11]
    return z


def encode(z):
    parts = [zlib.compress(x.half().numpy().tobytes(), 9) for x in z]
    offsets = np.cumsum([0] + list(map(len, parts))).astype("<u4")
    return offsets.tobytes() + b"".join(parts)


def loadcode(raw, n):
    offsets = np.frombuffer(raw, "<u4", n + 1)
    data = memoryview(raw)[4 * (n + 1) :]

    def fetch(k):
        return torch.tensor(
            np.frombuffer(zlib.decompress(data[offsets[k] : offsets[k + 1]]), "f2")
        ).float()

    return fetch


def seek(m, f, fetch, p, ids, warm):
    prev = -1
    out = []
    for i in ids:
        k = i if m == "frame" else i // 11
        if not warm or k != prev:
            z = fetch(k)[None] if m != "sin" else None
        prev = k
        out.append(f(phase(m, torch.tensor([i]), z, p)))
    return torch.cat(out)


def run(seed, kind):
    torch.manual_seed(seed)
    if seed == 949000:
        y = torch.rand(132, 3, 24, 32)
    else:
        data = Path(os.environ["VIDEO"]).read_bytes()
        assert (
            hashlib.sha256(data).hexdigest()
            == "ebb4c92a71f5a023b982e0eee19e062e04abccb13a63d352f45f52ec134ce872"
        )
        y = (
            torch.tensor(np.frombuffer(data, "uint8"))
            .view(132, 24, 32, 3)
            .permute(0, 3, 1, 2)
            / 255
        )
    ids = (
        torch.randint(132, (96,)).tolist()
        if kind == "aligned"
        else [
            k * 11 + j
            for k in torch.randint(12, (12,)).tolist()
            for j in torch.randperm(11)[:8].tolist()
        ]
    )
    for m in ["mirror", "frame", "affine", "chunk", "sin", "joint"]:
        torch.manual_seed(seed)
        f = net()
        batches = torch.randint(132, (500, 16))
        n = 132 if m == "frame" else 0 if m == "sin" else 12
        z = nn.Parameter(rand(n, 176 if m == "joint" else 16))
        p = nn.Parameter(torch.zeros(11, dict(mirror=16, affine=32).get(m, 0)))
        opt = torch.optim.Adam([*f.parameters(), z, p], lr=0.006)
        for t in batches:
            a = phase(m, t, z[t if m == "frame" else t // 11] if n else None, p)
            loss = (f(a) - y[t]).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        f.requires_grad_(False)
        raw = pack(*f.parameters(), p.detach())
        *w, p = load(raw)
        for a, b in zip(f.parameters(), w):
            a.copy_(b)
        records = encode(z.detach())
        fetch = loadcode(records, n)
        ref = seek(m, f, fetch, p, range(132), False)
        a, cold = timed(lambda: seek(m, f, fetch, p, ids, False))
        b, warm = timed(lambda: seek(m, f, fetch, p, ids, True))
        assert torch.equal(a, b) and torch.equal(b, ref[ids])
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(-10 * (ref - y).square().mean().log10()),
            model=len(raw) + len(records),
            latent=len(records) + 4 * p.numel(),
            cold=cold,
            eval_s=warm,
            sha=hashlib.sha256(raw + records).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ("aligned", "stress")
        for r in run(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == "mirror":
            print(r)
