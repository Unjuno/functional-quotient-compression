import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def rot(w, a):
    c, s = np.cos(a[:, None]), np.sin(a[:, None])
    u, v = w[..., ::2], w[..., 1::2]
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(-1, 16, 16)


alpha = np.array([0.1, 0.25, 0.4, 0.5, 0.75, 0.9], dtype="f")[:, None, None]


def dump(m, w, t):
    h = json.dumps([m, 16]).encode().ljust(128)
    if m == "soup":
        return h + ((w + t) / 2).tobytes()
    d = t - w
    if m in ["mirror", "chord"]:
        z = w.T @ t
        r = np.arange(0, 16, 2)
        d = np.arctan2(z[r, r + 1] - z[r + 1, r], z[r, r] + z[r + 1, r + 1])
    return h + w.tobytes() + d.tobytes()


def load(b):
    m = json.loads(b[:128])[0]
    z = np.frombuffer(b, "<f4", offset=128)
    w = z[:256].reshape(16, 16)
    d = z[256:]

    def f(a):
        if m == "soup":
            return w
        if m == "mirror":
            return rot(w, a[:, :, 0] * d)
        if m == "chord":
            return w + a * (rot(w, d[None]) - w)
        y = w + a * d.reshape(16, 16)
        if m == "polar":
            u, _, v = np.linalg.svd(y)
            return u @ v
        return y

    return f


def run(seed, kind):
    g = np.random.default_rng(seed)

    def rand(*shape):
        return g.normal(size=shape).astype("f")

    w = np.linalg.qr(rand(16, 16))[0]
    ang = g.uniform(-1, 1, 8).astype("f")
    d = 0.08 * rand(16, 16)

    def truth(a):
        return rot(w, a[:, :, 0] * ang) if kind == "aligned" else w + a * d

    x = rand(128, 16)
    t = np.linalg.lstsq(
        x, x @ truth(np.ones((1, 1, 1), "f"))[0] + 0.05 * rand(128, 16), rcond=None
    )[0]
    test = rand(6, 256, 16)
    shift = test.copy()
    shift[:, :, :4] *= 4
    target = truth(alpha)
    for m in ["soup", "dense", "polar", "chord", "mirror"]:
        b = dump(m, w, t)
        f = load(b)
        out = f(alpha)
        np.testing.assert_equal(out, load(bytes(bytearray(b)))(alpha))

        def err(x):
            return ((x @ out - x @ target) ** 2).sum((1, 2)) / ((x @ target) ** 2).sum(
                (1, 2)
            )

        times = []
        for _ in range(24):
            start = time.perf_counter()
            test @ f(alpha)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=float(err(test).mean()),
            shift=float(err(shift).mean()),
            curve=err(test).tolist(),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            eval_s=statistics.median(times[3:]),
            examples=1536,
            projection_macs=1536 * 256,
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
