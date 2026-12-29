import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def write(m, w, x, y):
    h = x @ w
    if m == "static":
        return np.empty((len(x), 0), "f")
    if m == "delta":
        d = np.zeros((*h.shape[:2], 16, 16), "f")
        for i in range(32):
            q = h[:, :, i : i + 1]
            d += q.swapaxes(-1, -2) @ (
                (y[:, :, i : i + 1] - q - q @ d)
                / (1e-6 + (q * q).sum(-1, keepdims=True))
            )
        return d
    if m == "rank":
        u, s, v = np.linalg.svd(np.linalg.pinv(h) @ (y - h), full_matrices=False)
        return np.concatenate(
            [u[..., :2] * s[..., None, :2], v[..., :2, :].swapaxes(-1, -2)], -1
        )
    dot = (h * y).reshape(*h.shape[:2], 32, 8, 2).sum((2, 4))
    if m == "gain":
        return dot / (h * h).reshape(*h.shape[:2], 32, 8, 2).sum((2, 4))
    return np.arctan2(
        (h[..., ::2] * y[..., 1::2] - h[..., 1::2] * y[..., ::2]).sum(2), dot
    )


def read(m, w, x, a):
    h = x @ w
    if m == "static":
        return h
    if m == "delta":
        return h + h @ a
    if m == "rank":
        return h + (h @ a[..., :2]) @ a[..., 2:].swapaxes(-1, -2)
    if m == "gain":
        return h * a[:, :, None].repeat(2, -1)
    c, s = np.cos(a[:, :, None]), np.sin(a[:, :, None])
    u, v = h[..., ::2], h[..., 1::2]
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(h.shape)


def dump(m, w, a):
    return json.dumps([m, 16, a.shape]).encode().ljust(128) + w.tobytes() + a.tobytes()


def replay(b, x):
    m, d, shape = json.loads(b[:128])
    z = np.frombuffer(b, "<f4", offset=128)
    return read(m, z[: d * d].reshape(d, d), x, z[d * d :].reshape(shape))


def timed(fn):
    times = []
    for _ in range(14):
        start = time.perf_counter()
        fn()
        times.append(time.perf_counter() - start)
    return statistics.median(times[3:])


def run(seed, kind):
    g = np.random.default_rng(seed)

    def rand(*shape):
        return g.normal(size=shape).astype("f")

    w = np.linalg.qr(rand(16, 16))[0]
    d = np.eye(16, dtype="f") + 0.3 * rand(32, 4, 16, 16) * (
        np.arange(16)[:, None] // 2 == np.arange(16) // 2
    )
    if kind == "stress":
        d = np.eye(16, dtype="f") + rand(32, 4, 16, 2) @ rand(32, 4, 2, 16) / 16
    x = rand(32, 4, 32, 16)
    test = rand(32, 4, 128, 16)
    y = x @ w @ d + 0.02 * rand(*x.shape)
    target = test @ w @ d
    for m in ["static", "delta", "rank", "gain", "mirror"]:
        a = write(m, w, x, y)
        out = read(m, w, test, a)
        b = dump(m, w, a)
        np.testing.assert_equal(out, replay(b, test))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=float(((out - target) ** 2).sum() / (target**2).sum()),
            model=len(dump(m, w, a[:1])),
            state=len(a[:1].tobytes()),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            write_s=timed(lambda: write(m, w, x, y)),
            eval_s=timed(lambda: read(m, w, test, a)),
            examples=16384,
            mac_per_query=256 + dict(rank=64, delta=256).get(m, 0),
            view_mults=dict(gain=16, mirror=32).get(m, 0),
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
