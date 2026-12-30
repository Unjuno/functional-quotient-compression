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


def matrix(m, p):
    w, d, f, z, *extra = p
    if m in ["mirror", "overlay"]:
        r = z @ extra[0] if extra else z
        return w + d @ (f[:, None] * r)
    return w


def change(m, p, i, on):
    w, d, f, z, *extra = p
    assert f[i] != on
    f[i] = on
    if m not in ["mirror", "overlay"]:
        v = z[i] @ extra[0] if m == "compact_inverse" else z[i]
        w += np.outer(d[:, i], v) * (1 if on else -1)
        if m == "snapshot" and not f.any():
            w[:] = extra[0]


def predict(buf, x):
    m, _, p = load(buf)
    return x @ matrix(m, p)


def run(seed, kind):
    g = np.random.default_rng(seed)

    def unit(n):
        a = g.normal(size=(n, 64))
        return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype("f")

    w = g.normal(0, 0.125, (64, 32)).astype("f")
    k = unit(16)
    x = unit(256)
    d = np.linalg.pinv(k.astype(float)).astype("f")
    b = np.linalg.qr(g.normal(size=(32, 4)))[0].T.astype("f")
    r = (
        g.normal(size=(16, 4)) @ b if kind == "aligned" else g.normal(0, 0.35, (16, 32))
    ).astype("f")
    orders = [(g.permutation(16), g.permutation(16)) for _ in range(100)]
    for m in ["inverse", "snapshot", "overlay", "mirror", "compact_inverse"]:
        p = [w.copy(), d, np.zeros(16, "f")] + (
            [r @ b.T, b] if m in ["mirror", "compact_inverse"] else [r]
        )
        if m == "snapshot":
            p.append(w.copy())
        errors = []
        half = []
        drift = []
        resets = 0
        start = time.perf_counter()
        for a, c in orders:
            for i in a:
                change(m, p, i, 1)
            buf = pack(m, [], p)
            errors.append(np.mean((predict(buf, k) - k @ w - r) ** 2))
            for i in c[:8]:
                change(m, p, i, 0)
            half.append(np.mean((k @ matrix(m, p) - k @ w - p[2][:, None] * r) ** 2))
            for i in c[8:]:
                change(m, p, i, 0)
            z = matrix(m, p)
            resets += int(w.tobytes() == z.tobytes())
            drift.append(float(abs(x @ z - x @ w).max()))
        elapsed = time.perf_counter() - start
        spill = float(np.mean((predict(buf, x) - x @ w) ** 2))
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            predict(buf, x)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(np.mean(errors)),
            half=float(np.mean(half)),
            resets=resets,
            drift=max(drift),
            spill=spill,
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            audit_s=elapsed,
            mac=256 * 64 * 32
            + 32768 * (m in ["mirror", "overlay"])
            + 2048 * (m == "mirror"),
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
