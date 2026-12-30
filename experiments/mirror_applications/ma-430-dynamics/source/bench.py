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


def solve(buf, u, profile=False):
    m, (limit, tol, gain, lo, hi), [w] = load(buf)
    x = np.zeros_like(u)
    idx = np.arange(len(u))
    counts = np.zeros(len(u), int)
    halt = mod = 0
    if m == "fixed64":
        for _ in range(limit):
            x = np.tanh(x @ w + u)
        return x, counts + limit, halt, mod
    for j in range(limit):
        z = x[idx]
        r = np.tanh(z @ w + u[idx]) - z
        if profile:
            t = time.perf_counter()
        counts[idx] += 1
        keep = abs(r).max(1) >= tol
        idx = idx[keep]
        z = z[keep]
        r = r[keep]
        if profile:
            halt += time.perf_counter() - t
        if not len(idx):
            break
        if profile:
            t = time.perf_counter()
        a = gain if m == "gain" or (m == "time" and j % 2) else 1.0
        if m == "mirror":
            if j:
                dr = r - prev[keep]
                dx = z - old[keep]
                a = np.clip(
                    -(dx * dr).sum(1, keepdims=True)
                    / ((dr * dr).sum(1, keepdims=True) + 1e-20),
                    lo,
                    hi,
                )
            prev = r
            old = z
        x[idx] = z + a * r
        if profile:
            mod += time.perf_counter() - t
    return x, counts, halt, mod


def run(seed, kind):
    g = np.random.default_rng(seed)
    q = np.linalg.qr(g.normal(size=(32, 32)))[0]
    w = ((q * np.linspace(0.1 if kind == "aligned" else -0.9, 0.9, 32)) @ q.T).astype(
        "f"
    )
    u = (
        g.normal(size=(512, 32)) * np.exp(g.uniform(np.log(0.02), np.log(2), (512, 1)))
    ).astype("f")
    ref = np.zeros_like(u, dtype=float)
    for _ in range(256):
        ref = np.tanh(ref @ w + u)
    for m in ["fixed64", "early", "gain", "time", "mirror"]:
        b = pack(m, [64, 1e-5, 1.5, 0.5, 2], [w])
        x, n, h, a = solve(b, u, True)
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            solve(b, u)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=np.mean((ref - x) ** 2),
            steps=n.mean(),
            cap=np.mean(n == 64),
            halt_s=h,
            mod_s=a,
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            mac=int(n.sum() * 1024),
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
