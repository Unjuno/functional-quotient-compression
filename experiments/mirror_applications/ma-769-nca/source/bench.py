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


def draw(p):
    if len(p) == 1:
        return p[0]
    u, s = p
    return u + s * rand(32, 256, 2, generator=torch.Generator().manual_seed(769))


def failure(x, w):
    a, b = w[..., 0, None, None], w[..., 1, None, None]
    for _ in range(10):
        n = sum(x.roll(d, k) for k in (-1, -2) for d in (-1, 1)) / 4
        x = torch.tanh(a * x + b * n)
    return (x.mean((-1, -2)) < 0.22).float()


def ece(p, y):
    return float(
        torch.zeros(10).scatter_add_(0, (10 * p).long().clamp_max(9), p - y).abs().sum()
        / len(y)
    )


def run(seed, kind):
    torch.manual_seed(seed)
    mu = torch.tensor([0.8, 0.35])
    w = mu + 0.15 * rand(256, 2)
    obs = w + 0.12 * rand(256, 2)
    var = 1 / (0.15**-2 + 0.12**-2)
    u = var * (obs / 0.12**2 + mu / 0.15**2)
    s = torch.tensor([var**0.5])
    x = torch.rand(256, 8, 8)
    x[128:] *= torch.rand(128, 8, 8) > 0.5
    if kind == "stress":
        w[:, 0] -= 0.15
    y = failure(x, w)
    for m, args in [
        ("full", [draw([u, s])]),
        ("mirror", [u, s]),
        ("point", [u[None]]),
        ("prior", [mu, torch.tensor([0.15])]),
        ("narrow", [u, s / 2]),
        ("wide", [u, s * 2]),
    ]:
        raw = pack(*args)
        p = load(raw)
        pred, e = timed(lambda: failure(x, draw(p)).mean(0))
        err = (pred - y).square()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            clean=float(err[:128].mean()),
            damaged=float(err[128:].mean()),
            ece=ece(pred, y),
            rate=float(y.mean()),
            model=len(raw),
            updates=draw(p).size(0) * 256 * 64 * 10,
            sha=hashlib.sha256(raw).hexdigest(),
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
