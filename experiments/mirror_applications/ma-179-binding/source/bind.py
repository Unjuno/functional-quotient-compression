import numpy as np
import hashlib, json, time, csv, sys
from pathlib import Path
from scipy.linalg import hadamard


def inverse(m, seed):
    g = np.random.default_rng(seed)
    if m == "correlation":
        k = np.exp(1j * g.uniform(-np.pi, np.pi, (4, 1, 33)))
        k[:, :, [0, -1]] = 1
        return lambda x: np.fft.irfft(np.fft.rfft(x) * k.conj()).astype("f")
    if m == "complex":
        k = np.exp(-1j * g.uniform(-np.pi, np.pi, (4, 1, 32))).astype("complex64")

        def apply(x):
            z = (x[..., ::2] + 1j * x[..., 1::2]) * k
            return np.stack([z.real, z.imag], -1).reshape(x.shape)

        return apply
    s = g.choice([-1, 1], (4, 1, 64)).astype("f")
    p = np.stack([g.permutation(64) for _ in range(4)])[:, None, :]
    if m == "sign":
        return lambda x: x * s
    if m == "permutation":
        return lambda x: np.take_along_axis(x, p, axis=2)
    if m == "map":
        return lambda x: np.take_along_axis(x, p, axis=2) * s
    if m == "walsh":

        def fw(x):
            y = x
            for step in (1, 2, 4, 8, 16, 32):
                a, b = y.reshape(*x.shape[:2], -1, 2, step).swapaxes(0, 3)
                y = np.stack([a + b, a - b], axis=0).swapaxes(0, 3).reshape(x.shape)
            return y / 8

        return lambda x: fw(fw(x) * s)
    if m == "hadamard":
        h = hadamard(64).astype("f") / 8
        return lambda x: ((x @ h) * s) @ h
    assert m in ["untied", "tied", "rank1"]
    return lambda x: x


eye = np.broadcast_to(np.eye(64, dtype="f"), (4, 64, 64))


def export(m, target, seed, w):
    key = target if m == "dense" else m
    a = inverse(key, seed)(eye)
    base = (a.transpose(0, 2, 1) @ w).mean(0)
    tensors = [w if m == "untied" else base]
    if m == "rank1":
        u, d, v = np.linalg.svd(w - base, full_matrices=False)
        tensors.extend([u[:, :, :1] * d[:, None, :1], v[:, :1]])
    return json.dumps([m, key, seed, 4, 64, 32]).encode().ljust(128) + b"".join(
        t.astype("<f4").tobytes() for t in tensors
    )


def load(b):
    m, key, seed, r, n, d = json.loads(b[:128])
    a = np.frombuffer(b, "<f4", offset=128)
    f = inverse(key, seed)
    state = 0
    if m == "dense":
        mat = f(eye)
        state = mat.nbytes
        f = lambda x: x @ mat
    if m == "rank1":
        w = a[: n * d].reshape(n, d)
        u = a[n * d : n * d + r * n].reshape(r, n, 1)
        v = a[n * d + r * n :].reshape(r, 1, d)
        return f, lambda x: x @ w + (x @ u) @ v, state
    w = a.reshape(-1, n, d)
    return f, lambda x: f(x) @ w, state


def error(x, y):
    return float(((x - y) ** 2).sum() / (x**2).sum())


def run(seed, kind, target):
    g = np.random.default_rng(seed)
    t = g.normal(size=(4, 64, 32)).astype("f")
    if kind == "aligned":
        t[1:] = t[0]
    z = g.normal(size=(4, 256, 64)).astype("f")
    key = seed + 1000000
    a = inverse(target, key)(eye)
    x = z @ a.transpose(0, 2, 1)
    w = a @ t
    y = z @ t
    for m in [
        "untied",
        "tied",
        "rank1",
        "map",
        "hadamard",
        "walsh",
        "sign",
        "permutation",
        "correlation",
        "complex",
        "dense",
    ]:
        b = export(m, target, key, w)
        f, forward, state = load(b)
        pred = forward(x)
        np.testing.assert_equal(pred, load(bytes(bytearray(b)))[1](x))
        start = time.perf_counter()
        for _ in range(50):
            forward(x)
        wall = (time.perf_counter() - start) / 50
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=error(y, pred),
            unbinding_nmse=error(z, f(x)),
            model=len(b),
            dense_cache=state,
            eval_s=wall,
            macs=1024
            * (
                64 * 32
                + dict(rank1=96, dense=4096, hadamard=8192, complex=128).get(m, 0)
            ),
            fft64=2048 if m == "correlation" else 0,
            butterfly_adds=1024 * 64 * 12 if m == "walsh" else 0,
            updates=0,
            sha=hashlib.sha256(b).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ["aligned", "private"]
        for r in run(seed, k, p["mirror_coordinate"])
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == p["mirror_coordinate"]:
            print(r["kind"], r["nmse"], r["model"])
