import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def walsh(n):
    a = (np.arange(16)[:, None] >> np.arange(4)) & 1
    return np.tile((a @ a.T) % 2, (1, n // 16))


def pack(m, c, path, p):
    return (
        json.dumps([m, c.shape[1], p, 0.02]).encode().ljust(128)
        + np.packbits(path).tobytes()
        + np.packbits(c).tobytes()
    )


def score(b, raw, y):
    m, n, p, e = json.loads(b[:128])
    path = np.unpackbits(np.frombuffer(b, "u1", 16, 128)).reshape(16, 8).astype("f")
    c = np.unpackbits(np.frombuffer(b, "u1", offset=144)).reshape(16, n).astype("f")
    r = np.unpackbits(raw, axis=1)[:, :n].astype("f")
    d = (n - (2 * r - 1) @ (2 * c - 1).T) / 2
    i = d.argmin(1)
    if m == "posterior":
        a = d.astype(float) * np.log(p / (1 - p))
        a -= np.logaddexp.reduce(a, axis=1)[:, None]
        k = (8 - (2 * y - 1) @ (2 * path - 1).T) / 2
        lp = np.logaddexp.reduce(a + k * np.log(e) + (8 - k) * np.log(1 - e), axis=1)
        return lp, i, np.exp(a)
    k = (path[i] != y).sum(1)
    return k * np.log(e) + (8 - k) * np.log(1 - e), i, None


def run(seed, kind):
    g = np.random.default_rng(seed)
    p = 0.1 if kind == "aligned" else 0.25
    bits = (np.arange(16)[:, None] >> np.arange(4)) & 1
    path = np.column_stack([bits, 1 - bits])
    ids = g.integers(16, size=8192)
    target = path[ids]
    flips = g.random(target.shape) < 0.02
    y = (target ^ flips).astype("f")
    clean = -np.mean(np.where(flips, np.log(0.02), np.log(0.98)).sum(1))
    mask = g.random((len(y), 16)) < p
    random = (g.choice(65536, 16, replace=False)[:, None] >> np.arange(16)) & 1
    for m, c in [
        ("raw", bits),
        ("random", random),
        ("repeat", np.tile(bits, (1, 4))),
        ("mirror", walsh(16)),
        ("posterior", walsh(16)),
    ]:
        b = pack(m, c, path, p)
        n = c.shape[1]
        raw = np.packbits(c[ids] ^ mask[:, :n], axis=1)
        lp, i, a = score(b, raw, y)
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            score(b, raw, y)
            ts.append(time.perf_counter() - t)
        k = (target[:, None] != path).sum(2)
        mass = 0.02**k * 0.98 ** (8 - k)
        true = mass[np.arange(len(i)), i] if a is None else (mass * a).sum(1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=-lp.mean() - clean,
            nll=-lp.mean(),
            mass=true.mean(),
            valid=mass.sum(1).mean(),
            miss=np.mean(i != ids),
            model=len(b),
            bits=n,
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            mac=len(i) * 16 * (n + 8 * (m == "posterior")),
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
