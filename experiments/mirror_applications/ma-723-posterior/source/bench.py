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


def fit(b, x, y, m):
    if m == "half":
        b = b[:, :3]
    if m == "isotropic":
        b = torch.eye(32)
    noise = torch.tensor([0.3])
    z = x @ b
    cov = torch.linalg.inv(torch.eye(b.size(1)) + z.mT @ z / 0.09)
    mean = cov @ z.mT @ y / 0.09
    if m in ("full", "isotropic"):
        return pack(noise, b @ mean, b @ cov @ b.T)
    if m == "point":
        return pack(noise, mean, b)
    return pack(noise, mean, b, cov.diagonal(dim1=1, dim2=2) if m == "diag" else cov)


def predict(p, x, m):
    noise, u = p[:2]
    if m in ("full", "isotropic"):
        z = x
    else:
        z = x @ p[2]
    v = noise.square()
    if m == "diag":
        v = v + (z.square() * p[-1][:, None]).sum(-1)
    elif m != "point":
        v = v + ((z @ p[-1]) * z).sum(-1)
    return (z @ u).squeeze(-1), v


def score(y, u, v):
    err = (y - u).square()
    return float((0.5 * ((2 * torch.pi * v).log() + err / v)).mean()), float(
        (err <= 1.644854**2 * v).float().mean()
    )


def run(seed, kind):
    torch.manual_seed(seed)
    d = torch.linalg.qr(rand(32, 6)).Q
    b = torch.linalg.svd(rand(128, 6) @ d.T, full_matrices=False).Vh[:6].T
    w = d @ rand(32, 6, 1)
    r = rand(32, 32, 1)
    if kind == "stress":
        w += 0.25 * (r - d @ (d.T @ r))
    x = rand(32, 1036, 32)
    x[:, 524:] *= 3
    y = x @ w + 0.3 * rand(32, 1036, 1)
    for m in ["full", "mirror", "diag", "point", "isotropic", "half"]:
        raw = fit(b, x[:, :12], y[:, :12], m)
        p = load(raw)
        (u, v), e = timed(lambda: predict(p, x[:, 12:], m))
        v = v.expand_as(u)
        a, c = score(y[:, 12:524, 0], u[:, :512], v[:, :512])
        o, h = score(y[:, 524:, 0], u[:, 512:], v[:, 512:])
        n = p[1].size(1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=a,
            coverage=c,
            ood=o,
            oodcov=h,
            model=len(raw),
            mac=(32 * n if n < 32 else 0)
            + n
            + (0 if m == "point" else n if m == "diag" else n * n + n),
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
