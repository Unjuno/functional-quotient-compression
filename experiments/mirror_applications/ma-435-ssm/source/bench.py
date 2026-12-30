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


def fit(m, y, seen):
    i, j = np.where(seen)
    token = np.where(seen, y, 0).sum(0) / seen.sum(0)
    if m == "token":
        return [token]
    if m == "domain":
        return [(np.where(seen, y, 0).sum(1) / seen.sum(1))[:, None]]
    if m == "table":
        return [np.where(seen, y, token)]
    X = np.column_stack([np.eye(8)[i], np.eye(16)[j]])
    z = np.linalg.lstsq(X, np.log(y[seen]) if m == "mirror" else y[seen], rcond=None)[0]
    if m == "mirror":
        z = np.exp(z)
    return [z[:8, None], z[8:]]


def scan(rate, d, t, u):
    a = np.exp(-np.broadcast_to(rate, (8, 16)))[d, t]
    h = 0
    out = []
    for r, x in zip(a, u):
        h = x + r * (h - x)
        out.append(h)
    return 3 * np.stack(out)


def decode(buf, *data):
    m, (floor,), p = load(buf)
    r = (
        p[0]
        if len(p) == 1
        else np.maximum(floor, p[0] + p[1])
        if m == "add"
        else p[0] * p[1]
    )
    return scan(r, *data)


def run(seed, kind):
    g = np.random.default_rng(seed)
    a, b = np.exp(g.uniform(-1, 1, (8, 1))), np.exp(g.uniform(-1, 1, 16))
    r = a * b if kind == "aligned" else (a + b) / 2
    seen = np.indices(r.shape).sum(0) % 4 != 0
    y = np.zeros_like(r)
    y[seen] = -np.log((g.binomial(512, np.exp(-r[seen])) + 0.5) / 513)
    d = np.arange(1024) % 8

    def data(mask):
        pool = np.array([np.flatnonzero(row) for row in mask])
        t = pool[d, g.integers(pool.shape[1], size=(64, 1024))]
        u = g.choice([-1.0, 1.0], t.shape).astype("f")
        return d, t, u

    held, known = data(~seen), data(seen)

    def loss(buf, z):
        logit = decode(buf, *z).astype(float)
        prob = 1 / (1 + np.exp(-scan(r, *z)))
        return np.mean(np.logaddexp(0, logit) - prob * logit)

    for m in ["token", "domain", "add", "table", "mirror"]:
        t = time.perf_counter()
        buf = pack(m, [0.01], fit(m, y, seen))
        fit_s = time.perf_counter() - t
        error = loss(buf, held)
        ts = []
        for _ in range(9):
            t = time.perf_counter()
            decode(buf, *held)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=error,
            known=loss(buf, known),
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit_s,
            updates=65536,
            factor_ops=128 if m in ["mirror", "add"] else 0,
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
