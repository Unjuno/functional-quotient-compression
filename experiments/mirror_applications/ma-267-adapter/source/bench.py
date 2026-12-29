import torch as t, numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def basis(seed):
    return t.from_numpy(
        np.random.default_rng(seed).normal(size=(16, 8)).astype("f") / 2
    )


def vera(a, s):
    return ((a[:, :4] * s[:, None, :4]) @ a[:, 4:].T) * s[:, None, 4:]


def svd(w, k):
    u, d, v = t.linalg.svd(w, full_matrices=False)
    return t.cat([(u[:, :, :k] * d[:, None, :k]).flatten(1), v[:, :k].flatten(1)], 1)


def prod(z):
    a, b = z.chunk(2, 1)
    return a.reshape(len(z), 16, -1) @ b.reshape(len(z), -1, 16)


def view(w, z, m):
    if m == "rank":
        return w + prod(z)
    a = z[:, None]
    if m == "gain":
        return w * (1 + a.repeat_interleave(2, -1))
    u, v = w[..., ::2], w[..., 1::2]
    c, s = a.cos(), a.sin()
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


def fit(z, fn, target, n):
    z.requires_grad_()
    opt = t.optim.Adam([z], lr=0.03)
    for _ in range(n):
        opt.zero_grad()
        (fn(z) - target).square().mean().backward()
        opt.step()
    return z.detach()


def dump(m, seed, s, idx, z):
    return (
        json.dumps([m, seed, len(idx), 16, 4, 8]).encode().ljust(128)
        + idx.byte().numpy().tobytes()
        + s.numpy().tobytes()
        + z.numpy().tobytes()
    )


def load(b):
    m, seed, n, *_ = json.loads(b[:128])
    i = t.tensor(list(b[128 : 128 + n]), dtype=t.long)
    p = t.frombuffer(bytearray(b[128 + n :]), dtype=t.float32)
    if m == "full":
        return lambda: prod(p.reshape(8, 128))
    a = basis(seed)

    def f():
        w = vera(a, p[:160].reshape(8, 20))
        if n:
            w[i] = view(w[i], p[160:].reshape(n, -1), m)
        return w

    return f


def run(seed, kind):
    t.manual_seed(seed)
    a = basis(seed)
    target = vera(a, 1 + 0.2 * t.randn(8, 20))
    target[:2] = target[:2] @ t.linalg.qr(t.randn(2, 16, 16)).Q
    if kind == "stress":
        target = t.randn(8, 16, 4) @ t.randn(8, 4, 16) / 4
    x = t.randn(8, 256, 16)
    y = x @ target
    start = time.perf_counter()
    s = fit(t.ones(8, 20), lambda z: vera(a, z), target, 200)
    w = vera(a, s)
    order = (w - target).square().mean((1, 2)).argsort(descending=True)
    base = time.perf_counter() - start
    for m, n in [("full", 0), ("vera", 0)] + [
        (m, n) for n in (1, 2, 4, 8) for m in ["rank", "gain", "mirror"]
    ]:
        start = time.perf_counter()
        i = order[:n]
        z = t.empty(0)
        if m == "rank":
            z = svd(target[i] - w[i], 1)
        if m in ["gain", "mirror"]:
            z = fit(t.zeros(n, 8), lambda z: view(w[i], z, m), target[i], 100)
        state = svd(target, 4) if m == "full" else s
        b = dump(m, seed, state, i, z)
        train = time.perf_counter() - start + (0 if m == "full" else base)
        f = load(b)
        out = x @ f()
        assert t.equal(out, x @ load(bytes(bytearray(b)))())
        times = []
        for _ in range(24):
            start = time.perf_counter()
            x @ f()
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            n=n,
            private_fraction=n / 8,
            ids=i.tolist(),
            nmse=float((out - y).square().sum() / y.square().sum()),
            model=len(b),
            cache=0 if m == "full" else 512,
            sha=hashlib.sha256(b).hexdigest(),
            updates=0 if m == "full" else 300 if m in ["gain", "mirror"] else 200,
            train_s=train,
            eval_s=statistics.median(times[3:]),
            examples=2048,
            projection_macs=2048 * 256,
            build_macs=8 * 256 * 4 + (n * 256 if m == "rank" else 0),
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
