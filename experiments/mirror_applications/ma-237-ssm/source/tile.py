import numpy as np, json, sys, time, csv, hashlib
from pathlib import Path


def rot(x, a):
    c = np.cos(a)
    s = np.sin(a)
    u, v = x[..., ::2], x[..., 1::2]
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(8, -1, 128)


def export(m, w, a):
    h = json.dumps([m, 8, 128, 16]).encode().ljust(128)
    if m == "full":
        return h + rot(w, a).astype("<f2").tobytes()
    if m == "tile":
        w = w.reshape(8, 16, 8, 16).transpose(0, 2, 1, 3)
    return (
        h
        + w.astype("<f2").tobytes()
        + (np.cos(a) if m == "gain" else a).astype("<f2").tobytes()
    )


def load(b):
    m, *_ = json.loads(b[:128])
    z = np.frombuffer(b, "<f2", offset=128)

    def f(x):
        if m == "full":
            return x.astype("f") @ z.reshape(8, 128, 128).astype("f")
        w = z[:16384].astype("f")
        a = z[16384:].reshape(8, 1, 8, 1).astype("f")
        if m == "tile":
            n = x.shape[1]
            t = (
                np.pad(x, ((0, 0), (0, -n % 16), (0, 0)))
                .astype("f")
                .reshape(8, -1, 16, 8, 16)
            )
            y = np.einsum("brikj,kljo->brilo", t, w.reshape(8, 8, 16, 16)).reshape(
                8, -1, 128
            )[:, :n]
        else:
            y = x.astype("f") @ w.reshape(128, 128)
        if m == "gain":
            return (y.reshape(8, -1, 8, 16) * a).reshape(y.shape)
        return rot(y, np.repeat(a[..., 0], 8, -1))

    return f


def run(seed, kind):
    g = np.random.default_rng(seed)
    n = 64 if kind == "aligned" else 17
    x = g.normal(size=(8, n, 128)).astype("f")
    w = (g.normal(size=(128, 128)) / 128**0.5).astype("f")
    a = np.repeat(g.uniform(-1, 1, (8, 1, 8)).astype("f"), 8, -1)
    target = rot(x @ w, a)
    x = x.astype("<f2")
    for m in ["full", "flat", "tile", "gain"]:
        b = export(m, w, a if m == "full" else a[..., ::8])
        f = load(b)
        y = f(x)
        np.testing.assert_equal(y, load(bytes(bytearray(b)))(x))
        start = time.perf_counter()
        for _ in range(20):
            f(x)
        wall = (time.perf_counter() - start) / 20
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            model=len(b),
            nmse=float(((y - target) ** 2).sum() / (target**2).sum()),
            dense_macs=8 * (n + (-n % 16 if m == "tile" else 0)) * 128**2,
            eval_s=wall,
            output_Bps=y.nbytes / wall,
            updates=0,
            sha=hashlib.sha256(b).hexdigest(),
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
        if r["mode"] == "tile":
            print(r)
