import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def walsh(n):
    a = (np.arange(16)[:, None] >> np.arange(4)) & 1
    return np.tile((a @ a.T) % 2, (1, n // 16))


def tables(n, m, g):
    if m == "flat":
        return [g.integers(2, size=(n * n, 32))]
    a = walsh(16)[:n]
    b = a[:, :8] ^ (np.arange(n)[:, None] >= 8)
    h = np.column_stack([a, b])
    return dict(balanced=[a, a], mirror=[h, b], reverse=[b, h])[m]


def pack(m, f, v, c):
    return (
        json.dumps([m, len(f), [a.shape for a in c]]).encode().ljust(128)
        + np.vstack([f, v]).astype("<f4").tobytes()
        + b"".join(np.packbits(a).tobytes() for a in c)
    )


def decode(b, x, raw):
    m, n, sh = json.loads(b[:128])
    off = 128 + 64 * (n + n * n)
    p = np.frombuffer(b, "<f4", (off - 128) // 4, 128).reshape(-1, 16)
    r = np.unpackbits(raw, axis=1).astype("f") * 2 - 1
    j = 0
    idx = 0
    for k, d in sh:
        c = (
            np.unpackbits(np.frombuffer(b, "u1", k * d // 8, off))
            .reshape(k, d)
            .astype("f")
            * 2
            - 1
        )
        idx = idx * n + (r[:, j : j + d] @ c.T).argmax(1)
        j += d
        off += k * d // 8
    return idx, np.tanh(x + p[idx // n] + p[n + idx])


def run(seed, kind):
    g = np.random.default_rng(seed)
    for n in [8, 16]:
        f = g.normal(size=(n, 16)).astype("f")
        v = g.normal(0, 0.1 if kind == "aligned" else 1, (n * n, 16)).astype("f")
        x = g.normal(size=(8192, 16)).astype("f")
        i = g.integers(n * n, size=len(x))
        noise = g.random((len(i), 32)) < 0.15
        y = np.tanh(x + f[i // n] + v[i])
        for m in ["flat", "balanced", "mirror", "reverse"]:
            c = tables(n, m, g)
            b = pack(m, f, v, c)
            addr = (
                c[0][i] if m == "flat" else np.column_stack([c[0][i // n], c[1][i % n]])
            )
            raw = np.packbits(addr ^ noise, axis=1)
            j, z = decode(b, x, raw)
            ts = []
            for _ in range(7):
                t = time.perf_counter()
                decode(b, x, raw)
                ts.append(time.perf_counter() - t)
            wrong = i // n != j // n
            yield dict(
                seed=seed,
                kind=kind,
                mode=m + str(n * n),
                error=float(np.mean((y - z) ** 2)),
                family=wrong.mean(),
                member=np.mean((~wrong) & (i != j)),
                miss=np.mean(i != j),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                eval_s=statistics.median(ts),
                mac=len(i) * sum(a.size for a in c),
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
        if r["mode"] == "mirror256":
            print(r)
