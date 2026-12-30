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


def signs(n):
    return (
        torch.randint(2, (n, 128), generator=torch.Generator().manual_seed(768)) * 2.0
        - 1
    )


def encode(g, b, m):
    if m == "direct":
        return pack(g)
    v = g @ b
    if m == "full":
        return pack(v, b)
    if m == "mean":
        return pack(g.view(-1, 4, 16).mean(1))
    n = 2 if m == "pair" else 4
    return pack((v.view(-1, n, 128) * signs(n)).sum(1), b)


def decode(p, m):
    if m == "direct":
        return p[0]
    if m == "mean":
        return p[0].repeat_interleave(4, 0)
    a, b = p
    if m == "full":
        return a @ b.T
    n = 2 if m == "pair" else 4
    d = (b[None] * signs(n)[:, None]).reshape(-1, 128)
    return (a @ (torch.linalg.pinv(d) if m == "solve" else d.T)).reshape(-1, 16)


def evolve(x, g):
    y = g[:, None, None].tanh()
    for _ in range(16):
        z = sum(x.roll(d, k) for k in (1, 2) for d in (-1, 1))
        x = 0.5 * x + 0.05 * z + 0.3 * y
    return x


def run(seed, kind):
    torch.manual_seed(seed)
    b = torch.linalg.qr(rand(128, 16)).Q.T
    g = rand(128, 16)
    u = rand(1, 16)
    if kind == "stress":
        g = u + 0.1 * g
    x = rand(128, 8, 8, 16)
    ref = evolve(x, g)
    for m in ["full", "mirror", "pair", "direct", "solve", "mean"]:
        raw = encode(g, b, m)
        p = load(raw)
        out, e = timed(lambda: evolve(x, decode(p, m)))
        j = torch.cdist(out.mean((1, 2)), ref.mean((1, 2))).argmin(1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - ref).norm() / ref.norm()),
            hit=float((j == torch.arange(128)).float().mean()),
            distinct=len(j.unique()),
            model=len(raw),
            mac=0 if len(p) == 1 else 128 * 16 * 128,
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
