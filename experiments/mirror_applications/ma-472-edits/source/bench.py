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


def last(ids):
    return np.array([np.flatnonzero(ids == i)[-1] for i in np.unique(ids)])


def edit(m, w, k, y, ids, b):
    if m == "sequential":
        z = w.copy()
        for u, v in zip(k, y):
            z += np.outer(u, v - u @ z) / (u @ u)
        return [z]
    if m in ["joint", "dedup"]:
        j = last(ids)
        k = k[j]
        y = y[j]
    if m == "joint":
        return [w + np.linalg.pinv(k) @ (y - k @ w)]
    r = y - k @ w
    return [w, k, r] if m == "add" else [w, k, r @ b, b]


def decode(buf, x):
    m, _, p = load(buf)
    y = x @ p[0]
    if len(p) == 1:
        return y
    r = x @ p[1].T @ p[2]
    return y + (r if len(p) == 3 else r @ p[3].T)


def run(seed, kind):
    g = np.random.default_rng(seed)

    def unit(x):
        return x / np.linalg.norm(x, axis=1, keepdims=True)

    w = g.normal(0, 0.125, (64, 32))
    b = np.linalg.qr(g.normal(size=(32, 4)))[0]
    k = unit(g.normal(size=(12, 64)) + 0.2 * g.normal(size=64))
    x = np.vstack([k, unit(g.normal(size=(256, 64)))]).astype("f")
    ids = np.arange(12 if kind == "aligned" else 16) % 12
    y = k[ids] @ w + g.normal(size=(len(ids), 4)) @ b.T
    for m in ["sequential", "add", "joint", "mirror", "dedup"]:
        pred = []
        err = []
        hashes = []
        start = time.perf_counter()
        for j in [np.arange(len(ids)), np.arange(len(ids))[::-1]]:
            p = edit(m, w, k[ids[j]], y[j], ids[j], b)
            buf = pack(m, [], p)
            hashes.append(hashlib.sha256(buf).hexdigest())
            pred.append(decode(buf, x))
            err.append(pred[-1][:12] - y[j][last(ids[j])])
        fit = time.perf_counter() - start
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(buf, x)
            ts.append(time.perf_counter() - t)
        extra = (
            0
            if len(p) == 1
            else len(p[1]) * (64 + p[2].shape[1]) + (128 if len(p) == 4 else 0)
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            success=np.mean(np.linalg.norm(err, axis=2) < 0.1),
            error=np.sqrt(np.mean(np.square(err))),
            drift=float(abs(pred[0][:12] - pred[1][:12]).max()),
            spill=np.mean((np.array(pred)[:, 12:] - x[12:] @ w) ** 2),
            model=len(buf),
            sha=hashes[0],
            reverse_sha=hashes[1],
            eval_s=statistics.median(ts),
            audit_s=fit,
            mac=len(x) * (2048 + extra),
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
