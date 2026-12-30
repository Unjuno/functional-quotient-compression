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


def pack(m, x, v):
    h = json.dumps([m, 0.8, 256, 64, 16, 127]).encode().ljust(128)
    if m == "mirror":
        a, i = cluster(x[:, :32], 16)
        b, j = cluster(x[:, 32:], 16)
        raw = np.vstack([a, b]).astype("<f4").tobytes() + (i * 16 + j).tobytes()
    elif m == "flat":
        a, i = cluster(x, 32)
        raw = a.astype("<f4").tobytes() + i.tobytes()
    elif m == "int8":
        raw = np.rint(x * 127).astype("i1").tobytes()
    else:
        raw = x.astype("<f2" if m == "half" else "<f4").tobytes()
    return h + v.astype("<f4").tobytes() + raw


def load(buf):
    m, t, n, d, l, s = json.loads(buf[:128])
    v = np.frombuffer(buf, "<f4", n * l, 128).reshape(n, l)
    raw = buf[128 + v.nbytes :]
    if m in ["mirror", "flat"]:
        i = np.frombuffer(raw[-n:], "u1")
        a = np.frombuffer(raw[:-n], "<f4").reshape(32, -1)
        x = a[i] if m == "flat" else np.column_stack([a[i // 16], a[16 + i % 16]])
    elif m == "int8":
        x = np.frombuffer(raw, "i1").reshape(n, d).astype("f") / s
    else:
        x = (
            np.frombuffer(raw, "<f2" if m == "half" else "<f4")
            .reshape(n, d)
            .astype("f")
        )
    return unit(x), v, t


def search(buf, q):
    x, v, t = load(buf)
    s = q @ x.T
    i = s.argmax(1)
    hit = s.max(1) >= t
    return np.where(hit, i, -1), v[i] * hit[:, None]


def queries(g, x, n, c):
    ids = g.integers(len(x), size=n)
    a = x[ids]
    z = g.normal(size=a.shape)
    z -= a * (a * z).sum(1, keepdims=True)
    return (a * c + np.sqrt(1 - c * c) * unit(z)).astype("f"), ids


def run(seed, kind):
    g = np.random.default_rng(seed)
    a, b = unit(g.normal(size=(32, 32))).reshape(2, 16, 32)
    x = unit(np.column_stack([a.repeat(16, 0), np.tile(b, (16, 1))]))
    x = unit(x + g.normal(0, 0.012 if kind == "aligned" else 0.08, x.shape))
    v = g.normal(size=(256, 16)).astype("f")
    pos, ids = queries(g, x, 1024, 0.9)
    neg, _ = queries(g, x, 2048, 0.78)
    q = np.vstack([pos, neg])
    for m in ["full", "half", "int8", "mirror", "flat"]:
        t = time.perf_counter()
        buf = pack(m, x, v)
        fit = time.perf_counter() - t
        i, y = search(buf, q)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            search(buf, q)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=np.mean(i[1024:] >= 0),
            recall=np.mean(i[:1024] == ids),
            wrong=np.mean((i[:1024] >= 0) & (i[:1024] != ids)),
            model=len(buf),
            keys=len(buf) - 128 - v.nbytes,
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            mac=3072 * 256 * 64,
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
