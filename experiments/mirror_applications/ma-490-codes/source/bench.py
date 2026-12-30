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


def fit(x, y, a, b, add):
    d = np.stack([x @ a, x @ b], -1).reshape(len(a), -1, 2)
    r = (y - x).reshape(len(a), -1, 1)
    z = np.linalg.pinv(d) @ r
    if not add:
        cross = (x @ a @ b).reshape(len(a), -1, 1)
        for _ in range(8):
            z += np.linalg.pinv(d + cross * z[:, ::-1, 0][:, None, :]) @ (
                r - d @ z - cross * z[:, 0:1] * z[:, 1:2]
            )
    return z[:, :, 0]


def decode(buf, x, swap=False):
    m, _, p = load(buf)
    if m == "private":
        return x @ p[0]
    u, v, i, z = p
    if swap:
        i = i[:, ::-1]
        z = z[:, ::-1]

    def term(h, j):
        k = i[:, j].astype(int)
        return ((h @ u[k, :, None]) * z[:, j, None, None]) @ v[k, None, :]

    h = x + term(x, 0)
    if m == "sequential":
        return h + term(h, 1)
    if m == "add":
        return h + term(x, 1)
    return h + term(h, 1)


def run(seed, kind):
    g = np.random.default_rng(seed)
    u, v = np.linalg.qr(g.normal(size=(8, 16, 2)))[0].transpose(2, 0, 1)
    a = u[:, :, None] * v[:, None, :]
    i = np.argwhere(~np.eye(8, dtype=bool))
    s = g.uniform(0.4, 0.8, i.shape) * g.choice([-1, 1], i.shape)
    l, r = (a[i[:, j]] * s[:, j, None, None] for j in range(2))
    w = np.eye(16) + l + r + (l @ r if kind == "aligned" else 0)
    x = g.normal(size=(64, 16))
    y = x @ w + g.normal(0, 0.03, (56, 64, 16))
    q = g.normal(size=(256, 16)).astype("f")
    for m in ["mirror", "reverse", "add", "private", "sequential"]:
        t = time.perf_counter()
        ids = i[:, ::-1] if m == "reverse" else i
        p = (
            [np.linalg.pinv(x) @ y]
            if m == "private"
            else [u, v, ids, fit(x, y, a[ids[:, 0]], a[ids[:, 1]], m == "add")]
        )
        b = pack(m, [], p)
        fit_s = time.perf_counter() - t
        cond = np.linalg.cond(decode(b, np.eye(16))).max()
        err = np.mean((decode(b, q) - q @ w) ** 2)
        swap = np.mean((decode(b, q, True) - q @ w) ** 2)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(b, q)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err,
            swap=swap,
            condition=float(cond),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit_s,
            mac=56 * 256 * (256 if m == "private" else 64),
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
