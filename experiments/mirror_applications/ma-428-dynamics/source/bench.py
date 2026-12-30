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


def signs(ids):
    return np.array(
        [[(-1) ** ((int(i) & j).bit_count()) for j in range(16)] for i in ids],
        dtype="f",
    )


def solve(buf, start):
    m, (gain, limit, tol), parts = load(buf)
    w = parts[0]
    x = np.broadcast_to(start, (8, *start.shape))
    b = 0
    if m == "init":
        x = x + gain * signs(parts[1])[:, None]
    if m == "mirror":
        b = gain * signs(parts[1])[:, None]
    if m in ["bias", "private"]:
        b = parts[1][:, None]
    for step in range(1, limit + 1):
        y = np.tanh(x @ w + b)
        if abs(y - x).max() < tol:
            break
        x = y
    return y, step, b


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = g.normal(size=(16, 16))
    w += w.T.copy()
    w = 1.45 * np.eye(16) + 0.08 * w / np.linalg.norm(w, 2)
    start = g.uniform(-1, 1, (128, 16)).astype("f")
    ids = np.arange(8)
    target = signs(ids) if kind == "aligned" else g.choice([-1, 1], (8, 16))
    for m in ["shared", "init", "bias", "private", "mirror"]:
        parts = [np.tile(w, (8, 1, 1)) if m == "private" else w]
        if m != "shared":
            parts.append(ids if m in ["init", "mirror"] else 0.75 * target)
        buf = pack(m, [0.75, 100, 1e-6], parts)
        y, n, b = solve(buf, start)
        ts = []
        for _ in range(5):
            t = time.perf_counter()
            solve(buf, start)
            ts.append(time.perf_counter() - t)
        res = abs(y - np.tanh(y @ w.astype("f") + b)).max(2)
        d = np.sqrt(1 - y.astype(float) ** 2)
        rho = abs(np.linalg.eigvalsh(d[..., None] * w * d[..., None, :])).max(2)
        s = np.sign(y)
        ok = (s == target[:, None]).all(2) & (rho < 1) & (res < 1e-5)
        i, j = np.triu_indices(8, 1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            success=ok.mean(),
            distinct=len(np.unique(np.sign(s.sum(1)), axis=0)),
            intersection=(ok[i] & ok[j]).mean(),
            collision=(s[i] == s[j]).all(2).mean(),
            rho=rho.max(),
            residual=float(res.max()),
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            steps=n,
            mac=n * 1024 * 256,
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
