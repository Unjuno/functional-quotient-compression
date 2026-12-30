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


from sklearn.datasets import load_digits
from torch import nn
import functools

data = torch.tensor(load_digits().data, dtype=torch.float32) / 8 - 1


def net():
    return nn.Sequential(
        nn.Linear(65, 128),
        nn.SiLU(),
        nn.Linear(128, 128),
        nn.SiLU(),
        nn.Linear(128, 64),
    )


def solve(f, x, m, p):
    def v(y, t):
        return f(torch.cat([y, torch.full_like(y[:, :1], t)], 1))

    if m in ("teacher", "heun"):
        n = 16 if m == "teacher" else 2
        for j in range(n):
            a = v(x, j / n)
            x = x + (a + v(x + a / n, (j + 1) / n)) / (2 * n)
        return x
    if m == "mirror":
        g = 2 * (x @ p[0] + p[1]).sigmoid()
    elif m == "global":
        g = 2 * p[0].sigmoid()
    else:
        g = torch.ones(1, 4)
    for j in range(4):
        a = v(x, j / 4)
        if m == "adaptive":
            if j == 0:
                prev = a
            if j == 1:
                ratio = (a - prev).norm(dim=1, keepdim=True) / prev.norm(
                    dim=1, keepdim=True
                ).clamp_min(0.001)
                g = torch.cat(
                    [torch.ones_like(ratio)] * 2
                    + [1 - ratio.clamp_max(0.5), 1 + ratio.clamp_max(0.5)],
                    1,
                )
        x = x + a * g[:, j : j + 1] / 4
    return x


@functools.lru_cache(None)
def train(seed):
    torch.manual_seed(seed)
    f = net()
    opt = torch.optim.Adam(f.parameters(), lr=0.003)
    for _ in range(1000):
        y = data[torch.randint(1400, (128,))]
        x = rand(128, 64)
        t = torch.rand(128, 1)
        loss = (f(torch.cat([x + t * (y - x), t], 1)) - (y - x)).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    f.requires_grad_(False)
    z = rand(512, 64)
    ref = solve(f, z, "teacher", [])
    out = {}
    for m in ["global", "mirror"]:
        p = [torch.zeros(1, 4, requires_grad=True)]
        if m == "mirror":
            p.insert(0, torch.zeros(64, 4, requires_grad=True))
        opt = torch.optim.Adam(p, lr=0.02)
        for _ in range(150):
            loss = (solve(f, z, m, p) - ref).square().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        out[m] = [t.detach() for t in p]
    return list(f.parameters()), out


def distance(y, x):
    a, b = y.double(), x.double()
    u, v = torch.cov(a.T), torch.cov(b.T)
    l, r = torch.linalg.eigh(u)
    h = (r * l.clamp_min(0).sqrt()) @ r.T
    return float(
        (a.mean(0) - b.mean(0)).square().sum()
        + u.trace()
        + v.trace()
        - 2 * torch.linalg.eigvalsh(h @ v @ h).clamp_min(0).sqrt().sum()
    )


def run(seed, kind):
    w, out = train(seed)
    torch.manual_seed(seed + 50)
    x = rand(512, 64) * (1 if kind == "aligned" else 1.5)
    f = net().requires_grad_(False)
    for a, b in zip(f.parameters(), w):
        a.copy_(b)
    ref = solve(f, x, "teacher", [])
    for m in ["mirror", "global", "euler", "heun", "adaptive", "teacher"]:
        raw = pack(*w, *out.get(m, []))
        p = load(raw)
        for a, b in zip(f.parameters(), p):
            a.copy_(b)
        y = solve(f, x, m, p[6:])
        ts = []
        for _ in range(31):
            start = time.perf_counter()
            solve(f, x, m, p[6:])
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((y - ref).square().mean()),
            fd=distance(y, data[1400:]),
            model=len(raw),
            nfe=32 if m == "teacher" else 4,
            eval_s=statistics.median(ts),
            p95=float(np.percentile(ts, 95)),
            sha=hashlib.sha256(raw).hexdigest(),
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
