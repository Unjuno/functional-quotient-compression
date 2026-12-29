import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def dump(m, c, idx, w):
    n = len(c)
    h = json.dumps([m, n, 32, 8, 4]).encode().ljust(128)
    if m == "dense":
        r = c.tobytes()
    if m == "int8":
        s = abs(c).max(1, keepdims=True) / 127
        r = s.tobytes() + np.rint(c / s).astype("i1").tobytes()
    if m == "rank":
        u, s, v = np.linalg.svd(c, full_matrices=False)
        r = (u[:, :4] * s[:4]).tobytes() + v[:4].tobytes()
    if m in ["mirror", "group"]:
        ids = np.arange(n, dtype="u1")
        a = np.stack(
            [np.roll(x, -8 * (i % 4)) if m == "mirror" else x for i, x in enumerate(c)]
        )
        r = ids.tobytes() + a.reshape(-1, 4, 32).mean(1).tobytes()
    return h + r + idx.tobytes() + w.tobytes()


def load(b):
    m, n, *_ = json.loads(b[:128])
    r = b[128 : -264 * n]
    idx = np.frombuffer(b, "u1", offset=len(b) - 264 * n, count=n * 8).reshape(n, 8)
    w = np.frombuffer(b, "<f4", offset=len(b) - 256 * n).reshape(n, 8, 8)

    def f(x):
        if m == "dense":
            c = np.frombuffer(r, "<f4").reshape(n, 32)
        elif m == "int8":
            c = np.frombuffer(r, "<f4", count=n)[:, None] * np.frombuffer(
                r, "i1", offset=4 * n
            ).reshape(n, 32)
        elif m == "rank":
            c = np.frombuffer(r, "<f4", count=n * 4).reshape(n, 4) @ np.frombuffer(
                r, "<f4", offset=n * 16
            ).reshape(4, 32)
        else:
            ids = np.frombuffer(r, "u1", count=n).astype(int)
            a = np.frombuffer(r, "<f4", offset=n).reshape(-1, 32)
            shift = 8 * (ids % 4) if m == "mirror" else np.zeros(n, int)
            c = a[ids[:, None] // 4, (np.arange(32) - shift[:, None]) % 32]
        j = (2 * x @ c.T - (c * c).sum(1)).argmax(1)
        y = np.take_along_axis(x, idx[j], axis=1)
        return j, np.einsum("ni,nij->nj", y, w[j]).argmax(1)

    return f


def run(seed, kind):
    g = np.random.default_rng(seed)

    def rand(*s):
        return g.normal(size=s).astype("f")

    a = rand(4, 32)
    c = rand(16, 32)
    if kind == "aligned":
        c = 0.08 * c + np.stack([np.roll(a[i // 4], 8 * (i % 4)) for i in range(16)])
    train = c + rand(16, 128, 32).mean(1)
    x = (c[:, None] + rand(16, 256, 32)).reshape(-1, 32)
    idx = np.argsort(abs(train), axis=1)[:, -8:].astype("u1")
    w = rand(16, 8, 8)
    old = load(dump("dense", train[:12], idx[:12], w[:12]))(x[:3072])[1]
    for m in ["dense", "int8", "rank", "group", "mirror"]:
        b = dump(m, train, idx, w)
        f = load(b)
        j, y = f(x)
        np.testing.assert_equal((j, y), load(bytes(bytearray(b)))(x))
        times = []
        for _ in range(24):
            start = time.perf_counter()
            f(x)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            accuracy=float((j == np.arange(4096) // 256).mean()),
            retention=float((y[:3072] == old).mean()),
            model=len(b),
            router=len(b) - idx.nbytes - w.nbytes,
            experts=idx.nbytes + w.nbytes,
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            eval_s=statistics.median(times[3:]),
            examples=4096,
            mac_per_input=576,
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
