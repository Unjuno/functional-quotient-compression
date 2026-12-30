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


def compile_bank(w, u, v):
    a = np.eye(w.shape[-1]) - w
    d = np.linalg.inv(a)
    p = d @ u
    q = v @ d
    return dict(
        shared=[d],
        private=[np.linalg.inv(a - u @ v)],
        direct=[d, p, q / (1 - v @ p)],
        mirror=[w, u, v],
    )


def decode(buf, x):
    m, (limit, tol), p = load(buf)
    if len(p) == 1:
        return x @ p[0], 1
    w, u, v = p
    if m == "direct":
        return x @ w + (x @ u) @ v, 1
    z = np.zeros_like(x)
    for n in range(1, limit + 1):
        y = x + z @ w + (z @ u) @ v
        if abs(y - z).max() < tol:
            break
        z = y
    return y, n


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = np.linalg.qr(g.normal(size=(32, 32)))[0] * (0.55 if kind == "aligned" else 0.88)

    def vec():
        a = g.normal(size=(8, 32, 1))
        return 0.3 * a / np.linalg.norm(a, axis=1, keepdims=True)

    u, v = vec(), vec().transpose(0, 2, 1)
    x = g.normal(size=(8, 128, 32)).astype("f")
    bank = compile_bank(w, u, v)
    ref = x @ bank["private"][0]
    for m, p in bank.items():
        b = pack(m, [64, 1e-6], p)
        y, n = decode(b, x)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(b, x)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=np.mean((y - ref) ** 2),
            residual=np.max(abs(y - x - y @ w - (y @ u) @ v)),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            steps=n,
            mac=n * 1024 * (1024 + 64 * (len(p) > 1)),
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
