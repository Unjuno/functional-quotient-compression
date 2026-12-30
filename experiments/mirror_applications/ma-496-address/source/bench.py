import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def walsh(n):
    a = (np.arange(16)[:, None] >> np.arange(4)) & 1
    return np.tile((a @ a.T) % 2, (1, n // 16))


def pack(m, v, c, r):
    h = json.dumps([m, c.shape[1], len(r), 16, 8]).encode().ljust(128)
    return h + v.astype("<f4").tobytes() + np.packbits(np.vstack([c, r])).tobytes()


def encode(c, r, i):
    if not len(r):
        return c[i].reshape(len(i), -1)
    return ((2 * (c[i] ^ r) - 1).sum(1) >= 0).astype(int)


def decode(b, raw):
    m, n, k, _, _ = json.loads(b[:128])
    v = np.frombuffer(b, "<f4", 128, 128).reshape(16, 8)
    a = (
        np.unpackbits(np.frombuffer(b, "u1", offset=640)).reshape(16 + k, n).astype("f")
        * 2
        - 1
    )
    x = np.unpackbits(raw, axis=1).astype("f") * 2 - 1
    if k:
        x = -x[:, None] * a[16:]
    else:
        x = x.reshape(-1, 4, n)
    i = (x.reshape(-1, n) @ a[:16].T).argmax(1).reshape(-1, 4)
    return i, v[i]


def run(seed, kind):
    g = np.random.default_rng(seed)
    v = g.normal(size=(16, 8)).astype("f")
    i = g.integers(16, size=(2048, 4))
    noise = g.random((2048, 256)) < (0.1 if kind == "stress" else 0)
    for n in [64, 128, 256]:
        roles = g.integers(2, size=(4, n))
        for m in ["random", "separate", "mirror"]:
            c = (
                g.integers(2, size=(16, n))
                if m == "random"
                else walsh(n // 4 if m == "separate" else n)
            )
            r = roles if m != "separate" else np.empty((0, n // 4), int)
            b = pack(m, v, c, r)
            raw = np.packbits(encode(c, r, i) ^ noise[:, :n], axis=1)
            j, y = decode(b, raw)
            ts = []
            for _ in range(7):
                t = time.perf_counter()
                decode(b, raw)
                ts.append(time.perf_counter() - t)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m + str(n),
                bits=n,
                error=np.mean(j != i),
                exact=np.mean((j == i).all(1)),
                mse=float(np.mean((v[i] - y) ** 2)),
                model=len(b),
                wire=raw.nbytes // len(i),
                sha=hashlib.sha256(b).hexdigest(),
                eval_s=statistics.median(ts),
                mac=i.size * 16 * c.shape[1],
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
        if r["mode"] == "mirror64":
            print(r)
