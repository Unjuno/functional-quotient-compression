import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def bits(i, n):
    return np.packbits((i[:, None] >> np.arange(n)) & 1).tobytes()


def ids(raw, n):
    return np.unpackbits(np.frombuffer(raw, "u1")).reshape(-1, n) @ (1 << np.arange(n))


def cluster(y, k, signed):
    def dist(c):
        a = y @ c.T
        return (y * y).sum(1)[:, None] + (c * c).sum(1) - 2 * (abs(a) if signed else a)

    c = y[:1]
    for _ in range(k - 1):
        c = np.vstack([c, y[dist(c).min(1).argmax()]])
    for _ in range(20):
        i = dist(c).argmin(1)
        neg = ((y * c[i]).sum(1) < 0) & signed
        v = y * np.where(neg, -1, 1)[:, None]
        c = np.stack([v[i == j].mean(0) if (i == j).any() else c[j] for j in range(k)])
    return c, i + 16 * neg


def pack(m, w, y):
    h = json.dumps([m, 512, 64, 8]).encode().ljust(128) + w.astype("<f4").tobytes()
    if m == "dense":
        return h + y.astype("<f4").tobytes()
    if m == "pca4":
        a = y.mean(0)
        v = np.linalg.svd(y - a, full_matrices=False)[2][:4]
        return (
            h
            + np.concatenate([a, v.ravel(), ((y - a) @ v.T).ravel()])
            .astype("<f4")
            .tobytes()
        )
    c, i = cluster(y, 32 if m == "vq32" else 16, m == "mirror")
    return h + c.astype("<f4").tobytes() + bits(i, 4 if m == "vq16" else 5)


def decode(b):
    m, n, d, l = json.loads(b[:128])
    w = np.frombuffer(b, "<f4", 64, 128).reshape(l, l)
    if m in ["dense", "pca4"]:
        z = np.frombuffer(b, "<f4", offset=384)
        y = (
            z.reshape(n, d)
            if m == "dense"
            else z[:64] + z[320:].reshape(n, 4) @ z[64:320].reshape(4, d)
        )
    else:
        k = 32 if m == "vq32" else 16
        c = np.frombuffer(b, "<f4", k * d, 384).reshape(k, d)
        i = ids(b[384 + 4 * k * d :], 4 if m == "vq16" else 5)
        y = (
            c[i % 16] * np.where(i[:, None] >= 16, -1.0, 1.0).astype("f")
            if m == "mirror"
            else c[i]
        )
    return w, y


def predict(b, x):
    w, y = decode(b)
    return np.tanh(x @ (w + y.reshape(-1, 8, 8)))


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = g.normal(0, 0.35, (8, 8)).astype("f")
    a = g.normal(0, 0.2, (32, 64))
    i = g.permutation(512) % 32
    y = (
        a[i % 16] * np.where(i[:, None] >= 16, -1, 1) if kind == "aligned" else a[i]
    ) + g.normal(0, 0.01, (512, 64))
    x = g.normal(size=(128, 8)).astype("f")
    target = np.tanh(x @ (w + y.reshape(-1, 8, 8)))
    for m in ["dense", "vq16", "vq32", "pca4", "mirror"]:
        t = time.perf_counter()
        b = pack(m, w, y)
        fit = time.perf_counter() - t
        err = np.mean((predict(b, x) - target) ** 2)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            predict(b, x)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err,
            delta=np.mean((decode(b)[1] - y) ** 2),
            model=len(b),
            bits=(len(b) - 384) * 8 / 512,
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            mac=512 * 128 * 64 + (512 * 4 * 64 if m == "pca4" else 0),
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
