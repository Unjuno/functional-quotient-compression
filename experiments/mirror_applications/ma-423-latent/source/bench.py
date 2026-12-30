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


def ridge(x, y, l):
    return np.linalg.solve(x.T @ x + l * np.eye(x.shape[1]), x.T @ y)


def fit(m, x, y):
    if m == "direct":
        return [ridge(x, y, 0.1)]
    if m == "nearest":
        return [x, y]
    if m == "solve":
        v = np.linalg.svd(np.column_stack([x, y]), full_matrices=False)[2][:4]
        return [v[:, : x.shape[1]], v[:, x.shape[1] :]]
    d = np.linalg.svd(y, full_matrices=False)[2][:4]
    return [d] if m == "oracle" else [ridge(x, y @ d.T, 0.1), d]


def decode(b, x):
    m, _, a = load(b)
    if m == "nearest":
        return a[1][np.argmin(((x[:, None] - a[0]) ** 2).sum(2), 1)]
    if m == "oracle":
        return x @ a[0].T @ a[0]
    if m == "direct":
        return x @ a[0]
    if m == "solve":
        return ridge(a[0].T, x.T, 0.01).T @ a[1]
    return x @ a[0] @ a[1]


def run(seed, k):
    g = np.random.default_rng(seed)
    y = g.normal(size=(384, 4)) @ g.normal(size=(4, 64)) / 2 + g.normal(
        0, 0.05, (384, 64)
    )
    x = (y[:, :16] + g.normal(0, 0.1, (384, 16)))[:, :k]
    y = y[:, 16:]
    for m in ["direct", "nearest", "oracle", "solve", "mirror"]:
        t = time.perf_counter()
        b = pack(m, [k], fit(m, x[:256], y[:256]))
        fit_s = time.perf_counter() - t
        q = (y if m == "oracle" else x)[256:].astype("f")
        loss = np.mean((decode(b, q) - y[256:]) ** 2)
        ts = []
        for _ in range(21):
            t = time.perf_counter()
            decode(b, q)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=k,
            mode=m,
            error=loss,
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=fit_s,
            eval_s=statistics.median(ts),
            products=dict(
                direct=128 * k * 48,
                nearest=128 * 256 * k,
                oracle=128 * 96 * 4,
                solve=16 * k + 128 * 4 * (k + 48),
                mirror=128 * 4 * (k + 48),
            )[m],
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in (2, 8, 16)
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
