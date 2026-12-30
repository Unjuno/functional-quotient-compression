import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def codes(m, seed):
    raw = (np.arange(32)[:, None] >> np.arange(5)) & 1
    if m == "raw":
        return raw
    if m == "mirror":
        return (raw @ raw.T) % 2
    if m == "repeat":
        return raw[:, np.arange(32) % 5]
    pool = np.random.default_rng(seed).integers(2, size=(1024, 32))
    if m == "random":
        return pool[:32]
    out = [pool[0]]
    d = np.full(len(pool), 33)
    for _ in range(31):
        d = np.minimum(d, (pool != out[-1]).sum(1))
        out.append(pool[d.argmax()])
    return np.stack(out)


def pack(m, w, z, c):
    return (
        json.dumps([m, 32, 16, c.shape[1]]).encode().ljust(128)
        + np.vstack([w, z]).astype("<f4").tobytes()
        + np.packbits(c).tobytes()
    )


def decode(b, x, r):
    m, n, l, d = json.loads(b[:128])
    p = np.frombuffer(b, "<f4", 768, 128).reshape(-1, 16)
    c = np.unpackbits(np.frombuffer(b, "u1", offset=3200)).reshape(n, d).astype("f")
    i = ((2 * r - 1) @ (2 * c.T - 1)).argmax(1)
    return i, np.tanh(x @ p[:l] + p[l:][i])


def run(seed, kind):
    g = np.random.default_rng(seed)
    x = g.normal(size=(8192, 16)).astype("f")
    z = g.normal(size=(32, 16)).astype("f")
    w = g.normal(0, 0.25, (16, 16)).astype("f")
    ids = g.integers(32, size=len(x))
    target = np.tanh(x @ w + z[ids])
    noise = g.random((len(x), 32)) < (0.1 if kind == "aligned" else 0.25)
    for m in ["raw", "random", "repeat", "mirror", "greedy"]:
        c = codes(m, seed)
        d = c.shape[1]
        b = pack(m, w, z, c)
        r = (c[ids] ^ noise[:, :d]).astype("f")
        i, y = decode(b, x, r)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(b, x, r)
            ts.append(time.perf_counter() - t)
        dist = (c[:, None] != c).sum(2)
        np.fill_diagonal(dist, 100)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(np.mean((target - y) ** 2)),
            miss=np.mean(i != ids),
            bits=d,
            dmin=int(dist.min()),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            mac=len(x) * (256 + 32 * d),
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
