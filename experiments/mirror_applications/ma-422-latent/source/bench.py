import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def pack(m, ids, p):
    h = json.dumps([m, ids, [a.shape for a in p]], separators=(",", ":")).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(a.astype("<f4").tobytes() for a in p)


def load(b):
    m, ids, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for shape in shapes:
        a = np.frombuffer(b, "<f4", int(np.prod(shape)), i).reshape(shape)
        parts.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, ids, parts


def decode(b, x):
    m, _, parts = load(b)
    if m == "dense":
        return parts[0] @ x
    z, v, *extra = parts
    w = z @ v
    if extra:
        ids, r = extra
        i = ids.astype(int)
        if m == "replace":
            a = np.empty((128, 64), "f")
            a[i] = r
            a[np.delete(np.arange(128), i)] = w
            w = a
        else:
            w[i] += r
    return w @ x


def fit(y, m, rand):
    if m == "dense":
        return pack(m, [], [y])
    d = 9 if m == "rank9" else 4
    v = np.linalg.svd(y, full_matrices=False)[2][:d]
    z = y @ v.T
    if m.startswith("rank"):
        return pack(m, [], [z, v])
    r = y - z @ v
    i = rand if m == "random16" else np.argsort(np.linalg.norm(r, axis=1))[-16:]
    if m == "replace":
        return pack(m, [], [np.delete(z, i, axis=0), v, i, y[i]])
    return pack(m, [], [z, v, i, r[i]])


def run(seed, k):
    g = np.random.default_rng(seed)
    y = g.normal(size=(128, 4)) @ g.normal(size=(4, 64)) / 2
    idx = g.permutation(128)[:k]
    y[idx] += g.normal(size=y.shape)[:k]
    train = y + g.normal(0, 0.03, y.shape)
    x = g.normal(0, 0.125, (64, 512)).astype("f")
    rand = g.permutation(128)[:16]
    for m in ["rank4", "rank9", "random16", "dense", "mirror", "replace"]:
        t = time.perf_counter()
        b = fit(train, m, rand)
        fit_s = time.perf_counter() - t
        err = np.mean((decode(b, x) - y @ x) ** 2, axis=1)
        ts = []
        for _ in range(21):
            t = time.perf_counter()
            decode(b, x)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=k,
            mode=m,
            error=err.mean(),
            outlier=err[idx].mean() if k else None,
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=fit_s,
            eval_s=statistics.median(ts),
            mac=128 * 64 * 512
            + (
                0
                if m == "dense"
                else (112 if m == "replace" else 128) * 64 * (9 if m == "rank9" else 4)
            ),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in (0, 4, 16, 32, 64)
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
