import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path

alpha = np.linspace(0, 1, 17, dtype="f")[:, None, None]


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def rotate(z, a):
    u, v = z[..., ::2], z[..., 1::2]
    c, s = np.cos(a), np.sin(a)
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(-1, 32, 32)


def mix(x, y, t):
    return (1 - t) * x + t * y


def dump(m, w, z, q):
    h = json.dumps([m, 32]).encode().ljust(128)
    if m == "weight":
        return h + (w * sigmoid(z)).tobytes() + (w * sigmoid(q)).tobytes()
    if m == "mirror":
        u, v = z[:, ::2], z[:, 1::2]
        r, s = q[:, ::2], q[:, 1::2]
        q = np.arctan2((u * s - v * r).sum(0), (u * r + v * s).sum(0))
    if m in ["mask", "nearest"]:
        z, q = sigmoid(z), sigmoid(q)
    return h + w.tobytes() + z.tobytes() + q.tobytes()


def load(b):
    m = json.loads(b[:128])[0]
    p = np.frombuffer(b, "<f4", offset=128)
    w = p[:1024].reshape(32, 32)
    z = p[1024:2048].reshape(32, 32)
    if m == "weight":
        return lambda t: mix(w, z, t)
    if m == "mirror":
        return lambda t: w * sigmoid(rotate(z, t * p[2048:]))
    q = p[2048:].reshape(32, 32)
    if m == "logit":
        return lambda t: w * sigmoid(mix(z, q, t))
    return lambda t: w * mix(z, q, t if m == "mask" else (t >= 0.5).astype("f"))


def run(seed, kind):
    g = np.random.default_rng(seed)

    def rand(*shape):
        return g.normal(size=shape).astype("f")

    w = rand(32, 32) / 32**0.5
    z = 2 * rand(32, 32)
    x = rand(256, 32)
    if kind == "aligned":
        path = rotate(z, alpha * g.uniform(-1, 1, 16).astype("f")) + 0.1 * alpha * rand(
            32, 32
        )
        q = path[-1]
        target = x @ (w * sigmoid(path))
    else:
        q = 2 * rand(32, 32)
        target = x @ (w * mix(sigmoid(z), sigmoid(q), alpha))

    def err(a, b):
        return float(((a - b) ** 2).sum() / (b * b).sum())

    for m in ["mask", "weight", "logit", "nearest", "mirror"]:
        b = dump(m, w, z, q)
        f = load(b)
        out = x @ f(alpha)
        np.testing.assert_equal(out, x @ load(bytes(bytearray(b)))(alpha))
        if m == "mask":
            ref = out
        if m == "weight":
            np.testing.assert_allclose(out, ref, atol=2e-6)
        times = []
        for _ in range(24):
            start = time.perf_counter()
            x @ f(alpha)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=err(out[1:-1], target[1:-1]),
            diff=err(np.diff(out, axis=0), np.diff(target, axis=0)),
            rough=float(np.sqrt((np.diff(out, 2, axis=0) ** 2).mean())),
            vs_mask=err(out, ref),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            eval_s=statistics.median(times[3:]),
            examples=4352,
            mac_per_input=1024,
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
