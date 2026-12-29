import torch as t, numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def basis(seed):
    return t.from_numpy(
        np.random.default_rng(seed).normal(size=(4, 8, 256)).astype("f") / 16
    )


def forward(x, w, b, c, drop=-1):
    d = (c.transpose(0, 1) @ b).reshape(4, 12, 16, 16)
    for i in range(4):
        x = x + 0.4 * (x @ (w[i] if i == drop else w[i] + d[i])).tanh()
    return x


def coords(m, a):
    if m == "full":
        return a.reshape(12, 4, 8)
    if m == "tied":
        return a[:, None].expand(12, 4, 8)
    u, v = a.reshape(-1, 16, 8).split([12, 4], 1)
    if m == "add":
        return u[0, :, None] + v[0, None]
    return (u[:, :, None] * v[:, None]).sum(0)


def dump(m, w, a, seed):
    return (
        json.dumps([m, seed, 12, 4, 8, 16]).encode().ljust(128)
        + w.numpy().tobytes()
        + a.detach().numpy().tobytes()
    )


def load(buf):
    m, seed, *_ = json.loads(buf[:128])
    b = basis(seed)
    z = t.frombuffer(bytearray(buf[128:]), dtype=t.float32)
    return lambda x, drop=-1: forward(
        x, z[:1024].reshape(4, 16, 16), b, coords(m, z[1024:].reshape(-1, 8)), drop
    )


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(4, 16, 16) / 4
    b = basis(seed + 10000)
    c = t.randn(12, 4, 8)
    if kind == "aligned":
        c = 0.05 * c + t.randn(12, 1, 8) * (1 + 0.5 * t.randn(1, 4, 8))
    xs = t.randn(200, 12, 32, 16)
    test = t.randn(12, 128, 16)
    ys = [forward(x, w, b, c) for x in xs]
    target = forward(test, w, b, c)
    base = forward(test, w, b, t.zeros_like(c))
    for m, n in dict(full=48, tied=12, add=16, mirror=16, rank2=32).items():
        t.manual_seed(seed + 20000)
        a = t.zeros(n, 8)
        if m in ["mirror", "rank2"]:
            a.reshape(-1, 16, 8)[:, 12:] = 1 + 0.1 * t.randn(n // 16, 4, 8)
        a.requires_grad_()
        opt = t.optim.Adam([a], lr=0.04)
        start = time.perf_counter()
        for x, y in zip(xs, ys):
            opt.zero_grad()
            (forward(x, w, b, coords(m, a)) - y).square().mean().backward()
            opt.step()
        train = time.perf_counter() - start
        with t.no_grad():
            buf = dump(m, w, a, seed + 10000)
            f = load(buf)
            out = f(test)
            assert t.equal(out, forward(test, w, b, coords(m, a)))

            def err(o):
                return float(
                    (o - target).square().sum() / (target - base).square().sum()
                )

            times = []
            for _ in range(24):
                start = time.perf_counter()
                f(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=err(out),
                drop=[err(f(test, i)) for i in range(4)],
                model=len(buf),
                code=len(buf) - 4224,
                cache=b.numel() * 4,
                sha=hashlib.sha256(buf).hexdigest(),
                updates=200,
                train_s=train,
                eval_s=statistics.median(times[3:]),
                examples=1536,
                mac_per_input=1024,
                projection_macs=4 * 12 * 8 * 256,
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
