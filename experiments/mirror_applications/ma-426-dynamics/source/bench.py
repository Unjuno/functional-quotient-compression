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
    a = np.where(seen, y, 0).sum(1, keepdims=True) / seen.sum(1, keepdims=True)
    if m == "task":
        return [a]
    if m == "table":
        return [np.where(seen, y, a)]
    if m == "als":
        for _ in range(40):
            b = (a * y * seen).sum(0) / (a * a * seen).sum(0)
            a = ((b * y * seen).sum(1) / (b * b * seen).sum(1))[:, None]
        return [a, b]
    X = np.column_stack([np.eye(16)[i], np.eye(12)[j]])
    z = np.linalg.lstsq(X, np.log(y[seen]) if m == "mirror" else y[seen], rcond=None)[0]
    if m == "mirror":
        z = np.exp(z)
    return [z[:16, None], z[16:]]


def decode(buf):
    m, (dt, n), p = load(buf)
    w = p[0] if len(p) == 1 else p[0] + p[1] if m == "additive" else p[0] * p[1]
    h = 1j * np.broadcast_to(w, (16, 12)) * dt / n
    x = np.ones(h.shape, complex)
    for _ in range(n):
        a = h * x
        b = h * (x + a / 2)
        c = h * (x + b / 2)
        d = h * (x + c)
        x += (a + 2 * b + 2 * c + d) / 6
    return x


def run(seed, kind):
    g = np.random.default_rng(seed)
    a, b = np.exp(g.uniform(-0.65, 0.65, (16, 1))), np.exp(g.uniform(-0.65, 0.65, 12))
    w = a * b if kind == "aligned" else (a + b) / 2
    y = w * np.exp(g.normal(0, 0.02, w.shape))
    seen = np.indices(w.shape).sum(0) % 4 != 0
    for m in ["mirror", "task", "table", "als", "additive"]:
        t = time.perf_counter()
        buf = pack(m, [0.25, 4], fit(m, y, seen))
        fit_s = time.perf_counter() - t
        x = decode(buf)
        ts = []
        for _ in range(21):
            t = time.perf_counter()
            decode(buf)
            ts.append(time.perf_counter() - t)
        err = abs(x - np.exp(0.25j * w)) ** 2
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err[~seen].mean(),
            train_cells=err[seen].mean(),
            trajectory=np.mean(abs(x.prod(1) - np.exp(0.25j * w.sum(1))) ** 2),
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            fit_s=fit_s,
            eval_s=statistics.median(ts),
            nfe=16,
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
