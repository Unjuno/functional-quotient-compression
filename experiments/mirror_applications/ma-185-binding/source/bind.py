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


def export(m, seed, w, joint):
    base = w.mean(0)
    if m == "untied":
        arr = [w]
    elif m == "compact":
        arr = [w[:, :16]]
    elif m == "tied":
        arr = [base]
    elif m == "rank1":
        u, d, v = np.linalg.svd(w - base, full_matrices=False)
        arr = [base, u[:, :, :1] * d[:, None, :1], v[:, :1]]
    else:
        k = "correlation" if m == "single" else m
        a = inverse(k, seed)(eye)
        arr = [(w.transpose(0, 2, 1) @ a.transpose(0, 2, 1)).sum(0)]
    return json.dumps([m, seed, joint, 4, 64, 32, 16]).encode().ljust(128) + b"".join(
        t.astype("<f4").tobytes() for t in arr
    )


def load(b):
    m, seed, joint, *_ = json.loads(b[:128])
    z = np.frombuffer(b, "<f4", offset=128)
    if m == "untied":
        return lambda: z.reshape(4, 64, 32)
    if m == "compact":
        return lambda: np.pad(z.reshape(4, 16, 32), ((0, 0), (0, 48), (0, 0)))
    if m == "tied":
        return lambda: np.broadcast_to(z.reshape(64, 32), (4, 64, 32))
    if m == "rank1":
        return lambda: (
            z[:2048].reshape(64, 32)
            + z[2048:2304].reshape(4, 64, 1) @ z[2304:].reshape(4, 1, 32)
        )
    k = "correlation" if m == "single" else m
    a = inverse(k, seed)(eye)
    code = z.reshape(32, 64)
    if joint and m != "single":
        h = np.linalg.pinv(
            a.transpose(0, 2, 1)[:, :16].reshape(64, 64).astype("d"), rcond=1e-6
        ).astype("f")
        return lambda: np.pad(
            (code @ h).T.reshape(4, 16, 32), ((0, 0), (0, 48), (0, 0))
        )
    return lambda: np.pad(
        np.stack([(code @ key[:, :16]).T for key in a]) * (4 / 7),
        ((0, 0), (0, 48), (0, 0)),
    )


def error(x, y):
    return float(((x - y) ** 2).sum() / (x**2).sum())


def run(seed, kind, target):
    g = np.random.default_rng(seed)
    w = g.normal(size=(4, 64, 32)).astype("f")
    if kind == "aligned":
        w[:, 16:] = 0
    x = g.normal(size=(4, 256, 64)).astype("f")
    y = x @ w
    joint = target == "bundle"
    for m in [
        "untied",
        "tied",
        "rank1",
        "compact",
        "correlation",
        "map",
        "hadamard",
    ] + (["single"] if joint else []):
        b = export(m, seed + 1000000, w, joint)
        decode = load(b)
        v = decode()
        np.testing.assert_equal(v, load(bytes(bytearray(b)))())
        start = time.perf_counter()
        for _ in range(50):
            x @ decode()
        wall = (time.perf_counter() - start) / 50
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=error(y, x @ v),
            unbinding_nmse=error(w, v),
            model=len(b),
            eval_s=wall,
            macs=1024 * 64 * 32
            + dict(rank1=8192, tied=0, untied=0, compact=0).get(m, 131072),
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
        if r["mode"] == "correlation":
            print(r["kind"], r["nmse"], r["model"])
