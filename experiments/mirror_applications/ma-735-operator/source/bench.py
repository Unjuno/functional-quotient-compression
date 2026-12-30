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


def grid(n):
    return torch.arange(n) / n


def basis(x):
    t = 2 * torch.pi * x[..., None] * torch.arange(1, 5)
    return torch.cat([t.sin(), t.cos()], -1)


def project(pos):
    b = basis(pos)
    return b @ torch.linalg.inv(b.mT @ b + 0.001 * torch.eye(8))


def resample(pos, linear):
    g = grid(16)
    delta = (g - pos[:, :, None]) % 1
    if not linear:
        return (
            torch.nn.functional.one_hot(
                torch.minimum(delta, 1 - delta).argmin(1), pos.size(1)
            )
            .float()
            .mT
        )
    left, i = delta.min(1)
    right, j = ((-delta) % 1).min(1)
    f = left / (left + right).clamp_min(1e-8)
    return (
        torch.zeros_like(delta)
        .scatter_add_(1, i[:, None], (1 - f)[:, None])
        .scatter_add_(1, j[:, None], f[:, None])
    )


def decode(p, m):
    if m in ("native", "full", "tied"):
        return p[0]
    if m == "mirror":
        return project(p[0]) @ p[1]
    return resample(p[0], m == "uniform") @ p[1]


def run(seed, kind):
    torch.manual_seed(seed)
    c = rand(512, 8)
    v = rand(16, 128, 8)
    decay = torch.exp(-0.08 * torch.arange(1, 5).square()).repeat(2)
    trunk = basis(grid(64)).T
    pos = (
        (grid(12) + 0.6 * (torch.rand(16, 12) - 0.5) / 12) % 1
        if kind == "aligned"
        else torch.rand(16, 6)
    )
    pos = pos.sort(1).values
    x = v @ basis(pos).mT
    y = (v * decay) @ trunk
    z = c @ basis(grid(16)).T
    base = torch.linalg.lstsq(z, c * decay, driver="gelsd").solution
    latent = torch.linalg.lstsq(
        z @ project(grid(16)), c * decay, driver="gelsd"
    ).solution
    for m in ["full", "mirror", "tied", "nearest", "native", "uniform"]:
        if m == "full":
            raw = pack(torch.linalg.pinv(c @ basis(pos).mT) @ (c * decay))
        elif m == "native":
            raw = pack(project(pos) @ latent)
        elif m == "tied":
            raw = pack(project(grid(pos.size(1))) @ latent)
        else:
            raw = pack(pos, latent if m == "mirror" else base)
        p = load(raw)
        out, e = timed(lambda: (x @ decode(p, m)) @ trunk)
        err = (out - y).norm(dim=(1, 2)) / y.norm(dim=(1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            worst=float(err.max()),
            sensors=pos.size(1),
            model=len(raw),
            mac=8 * (pos.size(1) + 64),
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
