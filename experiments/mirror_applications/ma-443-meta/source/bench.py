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


def stats(x, y):
    t = x.transpose(0, 2, 1)
    return t @ y / 8, t @ x / 8


def fit(m, x, y, q, target):
    if m == "ridge":
        return []
    b, h = stats(x, y)
    lr = 0 if m == "encoder" else 0.25
    a = q @ (np.eye(4) - lr * h)
    f = np.ones_like(b[:, :1]) if m == "maml" else b
    design = (a[:, :, :, None] * f[:, None, :, 0][:, :, None, :]).reshape(
        len(x) * 16, -1
    )
    rhs = (target - lr * q @ b).reshape(-1)
    return [np.linalg.lstsq(design, rhs, rcond=None)[0].reshape(4, -1)]


def adapt(buf, s, y):
    m, (lr, reg), [p, *e] = load(buf)
    x = s @ p
    if m == "ridge":
        t = x.transpose(0, 2, 1)
        return np.linalg.solve(t @ x + reg * np.eye(4), t @ y)
    z = e[0] if m == "maml" else e[0] @ (x.transpose(0, 2, 1) @ y / 8)
    if m in ["encoder", "ablate"]:
        return z
    return z + lr * x.transpose(0, 2, 1) @ (y - x @ z) / 8


def run(seed, kind):
    g = np.random.default_rng(seed)
    p = np.linalg.qr(g.normal(size=(16, 4)))[0].astype("f")

    def tasks(n, sd):
        z = g.normal(size=(n, 4, 1))
        x = g.normal(size=(n, 8, 16))
        q = g.normal(size=(n, 16, 16)) @ p
        return x, (x @ p) @ z + g.normal(0, sd, (n, 8, 1)), q, q @ z

    x, y, q, t = tasks(2048, 0.2)
    s, v, r, u = tasks(512, 0.2 if kind == "aligned" else 1.0)
    for m in ["maml", "encoder", "ablate", "ridge", "mirror"]:
        start = time.perf_counter()
        b = pack(m, [0.25, 0.04], [p] + fit(m, x @ p, y, q, t))
        fit_s = time.perf_counter() - start
        z = adapt(b, s, v)
        ts = []
        for _ in range(11):
            start = time.perf_counter()
            adapt(b, s, v)
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=np.mean((r @ z - u) ** 2),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=fit_s,
            eval_s=statistics.median(ts),
            steps=int(m in ["maml", "mirror"]),
            support_mac=dict(maml=576, encoder=560, ablate=560, ridge=672, mirror=624)[
                m
            ],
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
