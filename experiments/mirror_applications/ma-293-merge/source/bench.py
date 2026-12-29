import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path

i, j = np.triu_indices(6, 1)
i = i.repeat(2)
j = j.repeat(2)
sign = np.tile([1, -1], 15).astype("f")


def rot(w, a):
    c, s = np.cos(a[:, None]), np.sin(a[:, None])
    u, v = w[..., ::2], w[..., 1::2]
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(-1, 16, 16)


def dump(m, w, t):
    a = t - w
    if m in ["gain", "mirror"]:
        z = w.T @ t
        d = np.diagonal(z, axis1=1, axis2=2).reshape(-1, 8, 2).mean(-1)
        r = np.arange(0, 16, 2)
        a = (
            d - 1
            if m == "gain"
            else np.arctan2((z[:, r, r + 1] - z[:, r + 1, r]) / 2, d)
        )
    return (
        json.dumps([m, 6, 16, "upper +/-"]).encode().ljust(128)
        + w.tobytes()
        + a.tobytes()
    )


def load(b):
    m = json.loads(b[:128])[0]
    z = np.frombuffer(b, "<f4", offset=128)
    w = z[:256].reshape(16, 16)
    if m in ["mirror", "gain"]:
        a = z[256:].reshape(6, 8)

        def compose():
            p = a[i] + sign[:, None] * a[j]
            return rot(w, p) if m == "mirror" else w * (1 + p[:, None].repeat(2, -1))
    else:
        a = z[256:].reshape(6, 16, 16)

        def compose():
            if m == "product":
                r = w.T @ (w + a[j])
                return (w + a[i]) @ np.where(
                    sign[:, None, None] > 0, r, r.swapaxes(-1, -2)
                )
            v = w + a[i] + sign[:, None, None] * a[j]
            if m == "polar":
                u, _, vt = np.linalg.svd(v)
                return u @ vt
            return v

    return compose


def run(seed, kind):
    g = np.random.default_rng(seed)

    def rand(*shape):
        return g.normal(size=shape).astype("f")

    w = np.linalg.qr(rand(16, 16))[0]
    a = 0.45 * rand(6, 8)
    t = rot(w, a)
    truth = rot(w, a[i] + sign[:, None] * a[j])
    if kind == "stress":
        d = 0.06 * rand(6, 16, 16)
        t = w + d
        truth = w + d[i] + sign[:, None, None] * d[j]
    t = t + 0.02 * rand(6, 16, 16)
    x = rand(30, 256, 16)
    y = x @ truth
    for m in ["sum", "polar", "gain", "product", "mirror"]:
        b = dump(m, w, t)
        f = load(b)
        out = x @ f()
        np.testing.assert_equal(out, x @ load(bytes(bytearray(b)))())
        times = []
        for _ in range(24):
            start = time.perf_counter()
            x @ f()
            times.append(time.perf_counter() - start)

        def err(mask):
            return float(((out[mask] - y[mask]) ** 2).sum() / (y[mask] ** 2).sum())

        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=err(slice(None)),
            plus=err(sign > 0),
            minus=err(sign < 0),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            eval_s=statistics.median(times[3:]),
            examples=7680,
            projection_macs=7680 * 256,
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
