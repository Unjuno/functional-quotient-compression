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


def data(n, b):
    x = rand(n, b, 16).cumsum(0) * 0.2
    c = torch.randint(2, (n, b, 1)).float()
    return x, x + rand(*x.shape) * (0.05 + 0.95 * c), c


def track(m, p, y, c):
    h = torch.zeros_like(y[0])
    states = []
    for t, k in zip(y, c):
        d = t - h
        if m == "mlp":
            u = (
                k.unsqueeze(-1) * p[:4] + d.abs().unsqueeze(-1) * p[4:8] + p[8:12]
            ).tanh()
            g = (u @ p[12:16] + p[16]).sigmoid()
        elif m == "lookup":
            g = p[k.long()].sigmoid()
        elif m == "mirror":
            g = (p[0] + k * p[1]).sigmoid()
        elif m == "fixed":
            g = p.sigmoid()
        else:
            g = float(m == "copy")
        h = h + g * d
        states.append(h)
    return torch.stack(states)


def train(m, n):
    torch.manual_seed(849001)
    p = (rand(n) * 0.1).requires_grad_()
    opt = torch.optim.Adam([p], lr=0.08)
    torch.manual_seed(849002)
    for _ in range(100):
        x, y, c = data(16, 32)
        opt.zero_grad()
        (track(m, p, y, c) - x).square().mean().backward()
        opt.step()
    return p.detach()


from functools import lru_cache

train = lru_cache(None)(train)


def run(seed, kind):
    torch.manual_seed(seed)
    x, y, c = data(64, 128)
    if kind == "stress":
        c = 1 - c
    for m, n, cost in [
        ("mirror", 2, 1),
        ("fixed", 1, 0),
        ("mlp", 17, 132),
        ("lookup", 2, 0),
        ("copy", 0, 0),
        ("zero", 0, 0),
    ]:
        raw = pack(train(m, n) if n else torch.empty(0))
        p = load(raw)[0]
        out, e = timed(lambda: track(m, p, y, c))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=(out - x).square().mean().item(),
            peak=out.abs().max().item(),
            model=len(raw),
            state=len(out[-1, 0].numpy().tobytes()),
            mul=cost + 16,
            eval_s=e,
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
