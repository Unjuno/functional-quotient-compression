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


from scipy.interpolate import CubicSpline

grid = torch.linspace(0.02, 0.10, 9)


def response(t, kind):
    k = torch.arange(1, 17)
    h = torch.exp(-t[:, None] * k.square())
    return h if kind == "aligned" else h * (1 + 0.5 * torch.sin(180 * t[:, None] + k))


def interp(z, t, m):
    if m in ("mirror", "native"):
        return torch.tensor(
            CubicSpline(grid.numpy(), z.numpy(), bc_type="natural")(t.numpy())
        ).float()
    if m == "nearest":
        return z[(t[:, None] - grid).abs().argmin(1)]
    j = (torch.searchsorted(grid, t) - 1).clamp(0, 7)
    r = ((t - grid[j]) / (grid[j + 1] - grid[j]))[:, None]
    if m == "log":
        z = z.log()
    a = z[j] + r * (z[j + 1] - z[j])
    return a.exp() if m == "log" else a


def decode(p, t, m):
    if m == "full":
        return p[0], p[0]
    z = interp(p[0], t, m)
    return (z @ p[1] + p[2] if m == "mirror" else z), z


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(64, 16)
    y = x * response(grid, kind)[:, None]
    h = (x * y).sum(1) / x.square().sum(0)
    u = h.mean(0)
    b = torch.linalg.svd(h - u, full_matrices=False).Vh[:3]
    t = torch.cat([torch.linspace(0.0225, 0.0975, 16), torch.linspace(0.11, 0.26, 16)])
    v = rand(128, 16)
    target = response(t, kind)
    for m in ["full", "mirror", "linear", "native", "log", "nearest"]:
        raw = (
            pack((h - u) @ b.T, b, u)
            if m == "mirror"
            else pack(target if m == "full" else h)
        )
        p = load(raw)

        def evaluate():
            a, z = decode(p, t, m)
            return a[:, None] * v, z

        (out, z), e = timed(evaluate)
        ref = target[:, None] * v
        err = (out - ref).norm(dim=(1, 2)) / ref.norm(dim=(1, 2))
        corr = torch.corrcoef(
            torch.stack([torch.pdist(z[:16]), torch.pdist(target[:16])])
        )[0, 1]
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err[:16].mean()),
            extra=float(err[16:].mean()),
            corr=float(corr),
            model=len(raw),
            mac=48 if m == "mirror" else 0,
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
