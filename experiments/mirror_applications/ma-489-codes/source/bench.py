import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def omp(y, d):
    a = y @ d.T
    i = abs(a).argmax(1)
    r = np.arange(len(y))
    b = (y - a[r, i, None] * d[i]) @ d.T
    b[r, i] = 0
    j = abs(b).argmax(1)
    j = np.where(i == j, (j + 1) % len(d), j)
    ids = np.stack([i, j], 1)
    v = d[ids]
    z = (np.linalg.pinv(v.transpose(0, 2, 1)) @ y[:, :, None])[:, :, 0]
    c = np.zeros_like(a)
    c[r[:, None], ids] = z
    return c, ids, z


def learn(y, d, n):
    for _ in range(n):
        c, _, _ = omp(y, d)
        new = np.linalg.pinv(c) @ y
        empty = np.linalg.norm(new, axis=1) < 1e-8
        new[empty] = d[empty]
        d = unit(new)
    return d, *omp(y, d)


def pack(m, d, i=None, z=None):
    h = json.dumps([m, len(d), 64, 256, 2]).encode().ljust(128)
    return (
        h
        + d.astype("<f4").tobytes()
        + (b"" if i is None else i.astype("u1").tobytes() + z.astype("<f4").tobytes())
    )


def decode(b, q):
    m, n, l, t, k = json.loads(b[:128])
    d = np.frombuffer(b, "<f4", n * l, 128).reshape(n, l)
    if m != "dense":
        off = 128 + d.nbytes
        i = np.frombuffer(b, "u1", t * k, off).reshape(t, k)
        z = np.frombuffer(b, "<f4", t * k, off + i.nbytes).reshape(t, k)
        d = (d[i] * z[:, :, None]).sum(1)
    return q @ d.reshape(t, 8, 8)


def run(seed, kind):
    g = np.random.default_rng(seed)
    n = 12 if kind == "aligned" else 32
    d = unit(g.normal(size=(n, 64)))
    i = g.random((256, n)).argsort(1)[:, :2]
    z = g.uniform(0.5, 1.5, i.shape) * g.choice([-1, 1], i.shape)
    w = (d[i] * z[:, :, None]).sum(1).reshape(256, 8, 8)
    x = g.normal(size=(32, 8))
    q = g.normal(size=(128, 8)).astype("f")
    y = (np.linalg.pinv(x) @ (x @ w + g.normal(0, 0.05, (256, 32, 8)))).reshape(256, 64)
    init = unit(y[g.permutation(256)[:32]])
    for m in ["full", "small", "random", "mirror", "dense"]:
        t = time.perf_counter()
        if m == "dense":
            b = pack(m, y)
        else:
            if m == "full":
                bank, c, ids, v = learn(y, init, 12)
                atoms = bank
            elif m == "small":
                atoms, _, ids, v = learn(y, init[:12], 20)
            else:
                keep = (
                    g.permutation(32)[:12]
                    if m == "random"
                    else np.argsort((c * c).sum(0))[-12:]
                )
                atoms, _, ids, v = learn(y, bank[keep], 8)
            b = pack(m, atoms, ids, v)
        fit = time.perf_counter() - t
        if m == "full":
            pre = fit
        if m in ["random", "mirror"]:
            fit += pre
        err = np.mean((decode(b, q) - q @ w) ** 2)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(b, q)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err,
            model=len(b),
            active=0 if m == "dense" else 2,
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            mac=256 * 128 * 64 + (0 if m == "dense" else 256 * 2 * 64),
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
