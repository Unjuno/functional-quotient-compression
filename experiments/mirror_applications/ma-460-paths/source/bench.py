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


def cluster(data, signed):
    def unit(z):
        return z / np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)

    x = unit(data.reshape(len(data), -1))

    def sim(c):
        a = x @ c.T
        return abs(a) if signed else a

    idx = [0]
    for _ in range(3):
        idx.append(sim(x[idx]).max(1).argmin())
    c = x[idx]
    for _ in range(12):
        j = sim(c).argmax(1)
        s = np.where((x * c[j]).sum(1) < 0, -1, 1) if signed else np.ones(len(x), int)
        c = unit(np.stack([(x[j == i] * s[j == i, None]).sum(0) for i in range(4)]))
    return (j + 1) * s


def fit(m, x, y, true):
    if m in ["private", "mirror", "unsigned"]:
        w = np.linalg.pinv(x) @ y
        if m == "private":
            return [w]
        ids = cluster(w, m == "mirror")
    else:
        ids = true if m == "oracle" else cluster(y, True)
    pooled = np.stack(
        [
            (y[abs(ids) == i] * np.sign(ids[abs(ids) == i])[:, None, None]).mean(0)
            for i in range(1, 5)
        ]
    )
    return [np.linalg.pinv(x) @ pooled, ids]


def decode(b, x):
    _, _, p = load(b)
    out = x @ p[0]
    if len(p) == 1:
        return out
    i = p[1].astype(int)
    return out[abs(i) - 1] * np.sign(p[1])[:, None, None]


def run(seed, kind):
    g = np.random.default_rng(seed)
    ids = g.permutation(np.tile(np.arange(1, 5), 4)) * g.choice([-1, 1], 16)
    w = g.normal(0, 0.25, (4, 16, 8))[abs(ids) - 1] * np.sign(ids)[
        :, None, None
    ] + g.normal(0, 0.003 if kind == "aligned" else 0.10, (16, 16, 8))
    x = g.normal(size=(64, 16))
    y = x @ w + g.normal(0, 0.15, (16, 64, 8))
    q = g.normal(size=(256, 16)).astype("f")
    target = q @ w
    for m in ["private", "unsigned", "small", "oracle", "mirror"]:
        t = time.perf_counter()
        p = fit(m, x, y, ids)
        b = pack(m, [], p)
        fit_s = time.perf_counter() - t
        pred = decode(b, q)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(b, q)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=np.mean((target - pred) ** 2),
            modules=len(p[0]),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit_s,
            mac=len(p[0]) * 256 * 128,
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
