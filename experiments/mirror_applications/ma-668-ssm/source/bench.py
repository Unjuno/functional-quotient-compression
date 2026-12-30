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


def features(n):
    t = torch.arange(n) / 1024
    return torch.cos(2 * torch.pi * torch.arange(64)[:, None] * t) * torch.exp(-2 * t)


def conv(x, h):
    n = x.size(-1)
    return (
        x.sigmoid()
        * torch.fft.irfft(
            torch.fft.rfft(x, 2 * n) * torch.fft.rfft(h, 2 * n)[:, None], 2 * n
        )[..., :n]
    )


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


def bank():
    h = torch.ones(1, 1)
    for _ in range(6):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    signs = (
        torch.randint(2, (15, 64, 1), generator=torch.Generator().manual_seed(668)) * 2
        - 1
    )
    return torch.cat([torch.eye(64)[None], signs * h / 8])


def quant(w, n):
    s = w.abs().amax(-1, True).clamp_min(1e-12) / n
    return (w / s).round().clamp(-n, n), s


def encode(w, m, b):
    header = m.encode().ljust(128)
    if m == "full":
        return header + w.numpy().tobytes()
    ids = torch.full((32,), int(m == "fixed"))
    extra = b""
    if m in ("global", "mirror"):
        z = w @ b
        q, s = quant(z, 7)
        e = (z - q * s).square().sum(-1)
        ids = e.argmin(0) if m == "mirror" else e.sum(1).argmin().expand(32)
        extra = bytes(ids.tolist()) if m == "mirror" else bytes([int(ids[0])])
    z = (w[:, None] @ b[ids]).squeeze(1)
    q, s = quant(z, 127 if m == "int8" else 7)
    u = q.to(torch.int8)
    if m != "int8":
        u = (u[:, ::2] & 15) | (u[:, 1::2] << 4)
    return header + s.numpy().tobytes() + u.numpy().tobytes() + extra


def decode(raw, b):
    m = raw[:128].decode().strip()
    if m == "full":
        return torch.tensor(np.frombuffer(raw[128:], "f")).view(32, 64), None
    s = torch.tensor(np.frombuffer(raw[128:256], "f"))[:, None]
    q = torch.tensor(
        np.frombuffer(raw[256 : 2304 if m == "int8" else 1280], "i1")
    ).view(32, -1)
    if m != "int8":
        q = torch.stack([(q << 4) >> 4, q >> 4], -1).flatten(1)
    if m in ("plain", "int8"):
        return q * s, None
    ids = (
        torch.tensor(list(raw[1280:])).expand(32)
        if m != "fixed"
        else torch.ones(32, dtype=torch.long)
    )
    r = b[ids]
    return ((q * s)[:, None] @ r.mT).squeeze(1), r


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(32, 64)
    if kind == "aligned":
        w[torch.arange(32), torch.randint(64, (32,))] += 12
    x = rand(32, 8, 1024)
    f = features(1024)
    y = conv(x, w @ f)
    b = bank()
    for m in ["full", "plain", "fixed", "mirror", "global", "int8"]:
        start = time.perf_counter()
        raw = encode(w, m, b)
        fit = time.perf_counter() - start
        (a, r), g = timed(lambda: decode(raw, b))
        z = w if r is None else (w[:, None] @ r @ r.mT).squeeze(1)
        drift = float((conv(x, z @ f) - y).norm() / y.norm())
        out, e = timed(lambda: conv(x, a @ f))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - y).norm() / y.norm()),
            drift=drift,
            model=len(raw),
            mac=0 if r is None else 32 * 64 * 64,
            sha=hashlib.sha256(raw).hexdigest(),
            fit_s=fit,
            gen_s=g,
            eval_s=e,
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
