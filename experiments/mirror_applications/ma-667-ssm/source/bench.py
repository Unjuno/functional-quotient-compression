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


def trace(t, n):
    f, d = t.exp().chunk(2, 1)
    return torch.exp(torch.complex(-d, f)[:, :, None] * torch.arange(n))


def estimate(v):
    r = (v[:, :, 1:] / v[:, :, :-1]).mean(-1)
    return torch.cat([r.angle(), -r.abs().log()], 1).log().float()


def encode(t, m):
    if m in ("full", "truncate"):
        return [t]
    u = t.mean(0)
    if m == "shared":
        return [u]
    if m == "separate":
        return sum([encode(a, "mirror") for a in t.chunk(2, 1)], [])
    b = torch.linalg.svd(t - u, full_matrices=False).Vh[: 1 if m == "half" else 2]
    return [u, (t - u) @ b.T, b]


def decode(p):
    if len(p) == 1:
        return p[0].expand(24, 32)
    if len(p) == 6:
        return torch.cat([decode(p[:3]), decode(p[3:])], 1)
    return p[0] + p[1] @ p[2]


def generate(p, m):
    h = trace(decode(p), 2048).real.sum(1)
    if m == "truncate":
        h[:, 256:] = 0
    return h


def run(seed, kind):
    torch.manual_seed(seed)
    t = torch.cat(
        [torch.linspace(0.02, 0.5, 16), torch.linspace(0.0003, 0.002, 16)]
    ).log() + 0.12 * (
        rand(24, 2) @ rand(2, 32) / 2**0.5 if kind == "aligned" else rand(24, 32)
    )
    a = estimate(trace(t.double(), 256))
    x = rand(24, 8, 2048)
    y = conv(x, trace(t, 2048).real.sum(1))
    for m in ["full", "mirror", "half", "shared", "separate", "truncate"]:
        raw = pack(*encode(a, m))
        p = load(raw)
        h, g = timed(lambda: generate(p, m))
        out, e = timed(lambda: conv(x, h))

        def err(s):
            return float((out[..., s] - y[..., s]).norm() / y[..., s].norm())

        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err(slice(None)),
            short=err(slice(256)),
            tail=err(slice(256, None)),
            model=len(raw),
            mac=0 if len(p) == 1 else 24 * 32 * p[1].size(1),
            sha=hashlib.sha256(raw).hexdigest(),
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
