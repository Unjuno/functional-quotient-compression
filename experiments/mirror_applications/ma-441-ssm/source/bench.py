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


def memory(m):
    return np.zeros((32, {"table": 8, "delta": 16, "reset": 0}.get(m, 1), 16), "f")


def write(m, h, i, k, v, w):
    if m == "delta":
        h += k[:, :, None] * (v[:, None, :] - k[:, None, :] @ h)
        a = (k[:, None, :] @ h)[:, 0]
    elif m == "reset":
        a = np.zeros_like(v)
    else:
        j = i if m == "table" else 0
        h[:, j] = v
        a = h[:, j]
    return a @ w


def adapt(m, k, v, w):
    h = memory(m)
    for i in range(8):
        write(m, h, i, k[i], v[i], w)


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = g.normal(0, 0.25, (16, 16)).astype("f")
    v = g.normal(size=(8, 32, 16)).astype("f")
    k = g.normal(size=v.shape).astype("f")
    k /= np.linalg.norm(k, axis=2, keepdims=True)
    for mode in ["table", "delta", "latch", "mirror", "reset"]:
        b = pack(
            mode,
            [0.9999, 0.01 if kind == "stress" else 0] if mode == "mirror" else [],
            [w],
        )
        m, p, [d] = load(b)
        adapt(m, k, v, d)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            adapt(m, k, v, d)
            ts.append(time.perf_counter() - t)
        h = memory(m)
        snap = []
        noise = np.random.default_rng(seed + 100)
        elapsed = 0
        for i in range(8):
            if m == "mirror" and p[1]:
                x = noise.standard_normal((4096, 32, 16), dtype="f")
            t = time.perf_counter()
            a = write(m, h, i, k[i], v[i], d)
            pred = [a]
            for j in range(1, 4097):
                if m == "mirror":
                    h[:, 0] *= p[0]
                    if p[1]:
                        h[:, 0] += p[1] * x[j - 1]
                if j in (64, 512, 4096):
                    pred.append(h[:, 0] @ d if m == "mirror" else a.copy())
            elapsed += time.perf_counter() - t
            snap.append(np.mean((np.stack(pred) - v[i] @ w) ** 2, axis=(1, 2)))
        e = np.mean(snap, axis=0).astype(float)
        live = h[0].tobytes()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=e[-1],
            initial=e[0],
            lag64=e[1],
            lag512=e[2],
            model=len(b),
            live=len(live),
            sha=hashlib.sha256(b).hexdigest(),
            state_sha=hashlib.sha256(live).hexdigest(),
            eval_s=elapsed,
            adapt_s=statistics.median(ts) / 8,
            decay_mults=8 * 4096 * 32 * 16 if m == "mirror" else 0,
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
