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


def execute(m, w, s, x, thresholds):
    p = s[:, :16].reshape(-1, 4, 4).argmax(2)
    signs = np.ones_like(p) if m == "unsigned" else np.where(s[:, 16:20] < 0, -1, 1)
    if m == "fixed":
        depth = np.full(len(x), 4)
    elif m == "mod":
        rank = np.argsort(np.argsort(s[:, -1]))
        depth = 1 + rank * 4 // len(x)
    else:
        depth = 1 + (s[:, [-1]] > thresholds).sum(1)
    y = x.copy()
    for j in range(4):
        i = np.flatnonzero(depth > j)
        ids = p[i, j]
        if m == "expanded":
            ids = ids + 4 * (signs[i, j] < 0)
        y[i] = (y[i, None, :] @ w[ids])[:, 0]
        if m not in ["unsigned", "expanded"]:
            y[i] *= signs[i, j, None]
    return y, depth


def decode(b, c, x):
    m, t, [w, a] = load(b)
    return execute(m, w, c @ a, x, t)


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = np.linalg.qr(g.normal(size=(4, 16, 16)))[0].astype("f")
    c = g.normal(size=(3072, 12)).astype("f")
    x = g.normal(size=(1024, 16)).astype("f")
    s = c @ g.normal(0, 1 / np.sqrt(12), (12, 21))
    labels = s[:2048] + g.normal(0, 0.5 if kind == "stress" else 0, (2048, 21))
    t = [-0.67, 0, 0.67]
    target, depth = execute("mirror", w, s[2048:], x, t)
    for m in ["fixed", "unsigned", "mod", "mirror", "expanded"]:
        cols = list(range(16)) if m == "unsigned" else list(range(20))
        if m != "fixed":
            cols.append(20)
        start = time.perf_counter()
        a = np.linalg.lstsq(c[:2048], labels[:, cols], rcond=None)[0]
        b = pack(m, t, [np.concatenate([w, -w]) if m == "expanded" else w, a])
        fit = time.perf_counter() - start
        y, n = decode(b, c[2048:], x)
        ts = []
        for _ in range(11):
            start = time.perf_counter()
            decode(b, c[2048:], x)
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(np.mean((y - target) ** 2)),
            steps=n.mean(),
            depth_match=np.mean(n == depth),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            mac=int(n.sum() * 256 + 1024 * a.size),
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
