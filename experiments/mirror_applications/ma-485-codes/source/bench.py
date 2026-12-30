import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def cluster(x, k):
    c = x[:1]

    def dist():
        return ((x[:, None] - c) ** 2).sum(2)

    for _ in range(k - 1):
        i = dist().min(1).argmax()
        c = np.vstack([c, x[i]])
    for _ in range(20):
        i = dist().argmin(1)
        c = np.stack([x[i == j].mean(0) if (i == j).any() else c[j] for j in range(k)])
    return c, i.astype("u1")


def assign(x, c):
    return ((x[:, None] - c) ** 2).sum(2).argmin(1).astype("u1")


def pack(m, w, x, seen):
    h = json.dumps([m, 256, 16, 32]).encode().ljust(128) + w.astype("<f4").tobytes()
    if m == "dense":
        return h + x.astype("<f4").tobytes()
    if m == "int8":
        return h + np.clip(np.rint(x * 32), -128, 127).astype("i1").tobytes()
    a = x[:, :8] if m == "mirror" else x
    c, _ = cluster(a[seen], 16)
    i = assign(a, c)
    if m == "flat":
        return h + c.astype("<f4").tobytes() + (i[::2] * 16 + i[1::2]).tobytes()
    r = x[:, 8:] if m == "mirror" else x - c[i]
    d, _ = cluster(r[seen], 16)
    j = assign(r, d)
    return h + np.vstack([c, d]).astype("<f4").tobytes() + (16 * i + j).tobytes()


def decode(b, q):
    m, n, d, s = json.loads(b[:128])
    w = np.frombuffer(b, "<f4", 256, 128).reshape(d, d)
    raw = b[1152:]
    if m == "dense":
        x = np.frombuffer(raw, "<f4").reshape(n, d)
    elif m == "int8":
        x = np.frombuffer(raw, "i1").reshape(n, d).astype("f") / s
    else:
        cut = n // 2 if m == "flat" else n
        z = np.frombuffer(raw[-cut:], "u1")
        i, j = z // 16, z % 16
        c = np.frombuffer(raw[:-cut], "<f4").reshape(-1, 8 if m == "mirror" else 16)
        if m == "flat":
            x = c[np.stack([i, j], 1).ravel()]
        elif m == "mirror":
            x = np.column_stack([c[i], c[16 + j]])
        else:
            x = c[i] + c[16 + j]
    return np.tanh(q @ w + x[:, None])


def run(seed, kind):
    g = np.random.default_rng(seed)
    a, b = g.normal(size=(2, 16, 8))
    z = np.column_stack([a.repeat(16, 0), np.tile(b, (16, 1))])
    rot = np.linalg.qr(g.normal(size=(16, 16)))[0]
    if kind == "stress":
        z = z @ rot
    seen = (np.indices((16, 16)).sum(0).ravel() % 4) != 0
    x = z + g.normal(0, 0.03, z.shape)
    w = g.normal(0, 0.25, (16, 16)).astype("f")
    q = g.normal(size=(64, 16)).astype("f")
    target = np.tanh(q @ w + z[:, None])
    for m in ["dense", "flat", "residual", "mirror", "int8"]:
        t = time.perf_counter()
        buf = pack(m, w, x, seen)
        fit = time.perf_counter() - t
        err = (decode(buf, q) - target) ** 2
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(buf, q)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err[~seen].mean(),
            known=err[seen].mean(),
            model=len(buf),
            bits=(len(buf) - 1152) * 8 / 256,
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            mac=64 * 256,
            activations=256 * 64 * 16,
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
