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
    if m == "hadamard":
        h = hadamard(64).astype("f") / 8
        return lambda x: ((x @ h) * s) @ h
    assert m in ["untied", "tied", "rank1"]
    return lambda x: x


eye = np.broadcast_to(np.eye(64, dtype="f"), (4, 64, 64))


def codec(m, seed):
    if m == "compact":
        return lambda x: x[:, :, :16], lambda b: np.pad(b, ((0, 0), (0, 0), (0, 48)))
    if m.startswith("joint"):
        a = inverse(m[5:], seed)(eye).transpose(0, 2, 1)
        pinv = np.linalg.pinv(a[:, :16].reshape(64, 64).astype("d"), rcond=1e-6).astype(
            "f"
        )
        return lambda x: (x @ a).sum(0), lambda b: np.pad(
            (b @ pinv).reshape(-1, 4, 16).transpose(1, 0, 2), ((0, 0), (0, 0), (0, 48))
        )
    if m == "tensor":
        q = np.linalg.qr(np.random.default_rng(seed).normal(size=(4, 4)))[0].astype("f")
        return lambda x: (q @ x.reshape(4, -1)).reshape(x.shape), lambda x: (
            q.T @ x.reshape(4, -1)
        ).reshape(x.shape)
    if m in ("untied", "slots", "rank1"):
        return lambda x: x, lambda x: x
    f = inverse(m, seed)
    a = f(eye)
    return lambda x: (x @ a.transpose(0, 2, 1)).sum(
        0
    ), lambda b: f(np.broadcast_to(b, (4, *b.shape))) / 4


def export(m, target, seed, w):
    key = m
    base = w.mean(0)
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
    enc, read = codec(m, seed)
    f = lambda x: read(enc(x))
    state = enc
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
    w = g.normal(size=(4, 64, 32)).astype("f")
    w[1:] = w[0]
    x = g.normal(size=(4, 256, 64)).astype("f")
    if kind == "aligned":
        x[:, :, 16:] = 0
    y = x @ w
    for m in [
        "untied",
        "slots",
        "rank1",
        "map",
        "hadamard",
        "correlation",
        "compact",
        "jointcorrelation",
        "jointmap",
        "jointhadamard",
    ]:
        b = export(m, target, seed + 1000000, w)
        f, forward, enc = load(b)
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
            unbinding_nmse=error(x, f(x)),
            model=len(b),
            bundle=len(enc(x).tobytes()),
            eval_s=wall,
            macs=1024
            * (
                64 * 32
                + dict(
                    jointcorrelation=5120,
                    jointmap=5120,
                    jointhadamard=5120,
                    rank1=96,
                    tensor=512,
                    map=4096,
                    hadamard=12288,
                    correlation=4096,
                ).get(m, 0)
            ),
            fft64=2048 if m == "correlation" else 0,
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
        if r["mode"] == "jointcorrelation":
            print(r["kind"], r["nmse"], r["model"])
