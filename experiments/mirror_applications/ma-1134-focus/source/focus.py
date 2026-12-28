import numpy as np, tifffile, json, sys, hashlib, csv
from statistics import mean
from pathlib import Path
from time import perf_counter as clock

bins = np.rint(np.hypot(*(np.indices((63, 63)).reshape(2, -1) - 31))).astype(int)


def norm(a):
    a = np.maximum(a, 0)
    return a / a.sum(1, keepdims=True)


def load(fresh):
    a = tifffile.imread(
        next(Path("data").glob("BIL*.tif" if fresh else "psf*.tif"))
    ).astype(float)
    center = np.array(np.unravel_index(a[::2].mean(0).argmax(), a.shape[1:])).clip(
        31, len(a[0]) - 32
    )
    i, j = center
    x = a[:, i - 31 : i + 32, j - 31 : j + 32]
    bg = np.median(np.concatenate([x[:, 0], x[:, -1], x[:, :, 0], x[:, :, -1]], 1), 1)
    return norm(x.reshape(len(x), -1) - bg[:, None]), center.tolist()


def fit(m, x):
    if m in ["oracle", "linear"]:
        return [x]
    mu = x.mean(0, keepdims=True)
    if m == "mean":
        return [mu]
    if m.startswith("pca"):
        v = np.linalg.svd(x - mu, full_matrices=False)[2][: int(m[-1])]
        return [mu, v, (x - mu) @ v.T]
    r = np.stack([np.bincount(bins, a) / np.bincount(bins) for a in x])
    if m == "radial":
        return [r]
    d = x - r[:, bins]
    idx = np.argsort(abs(d), axis=1)[:, -64:].astype("<u2")
    return [r, idx, np.take_along_axis(d, idx, 1)]


def decode(m, x, n):
    if m == "oracle":
        return x[0][1::2]
    if m == "mean":
        return np.repeat(x[0], n, 0)
    if m.startswith("pca"):
        a = x[0] + x[2] @ x[1]
    elif m == "linear":
        a = x[0]
    else:
        a = x[0][:, bins]
        if m == "view":
            a[np.arange(len(a))[:, None], x[1]] += x[2]
    return norm((a[:-1] + a[1:]) * 0.5)


def codec(m, x, n, c):
    arrays = [a.astype("<f4") if a.dtype.kind == "f" else a for a in x]
    h = json.dumps(
        dict(
            mode=m,
            center=c,
            step_um=0.3,
            side=63,
            n=n,
            wiener=0.003,
            arrays=[(a.shape, a.dtype.str) for a in arrays],
        )
    ).encode()
    assert len(h) <= 256
    b = h.ljust(256) + b"".join(a.tobytes() for a in arrays)
    meta = json.loads(b[:256])
    offset = 256
    out = []
    for s, d in meta["arrays"]:
        a = np.frombuffer(b, d, np.prod(s), offset).reshape(s)
        out.append(a)
        offset += a.nbytes
    assert offset == len(b)
    k = decode(meta["mode"], out, meta["n"])
    np.testing.assert_allclose(k, decode(m, x, n), atol=1e-6)
    return k, len(b), hashlib.sha256(b).hexdigest()


def fft(x):
    a = np.pad(x.reshape(-1, 63, 63), ((0, 0), (0, 33), (0, 33)))
    return np.fft.rfft2(np.roll(a, (-31, -31), axis=(1, 2)))


def run(seed, x, c):
    rng = np.random.default_rng(seed)
    ref = x[1::2]
    y = np.zeros((len(ref), 96, 96))
    for a in y:
        for _ in range(40):
            i, j = rng.integers(0, 92, 2)
            u, v = rng.integers(4, 36, 2)
            a[i : i + u, j : j + v] = rng.integers(2)
    b = np.fft.irfft2(fft(ref) * np.fft.rfft2(y)) + rng.normal(0, 0.005, y.shape)
    for m in ["radial", "view", "linear", "pca1", "pca4", "mean", "oracle"]:
        start = clock()
        state = fit(m, x if m == "oracle" else x[::2])
        build = clock() - start
        start = clock()
        k, size, h = codec(m, state, len(ref), c)
        cold = clock() - start
        err = np.linalg.norm(k - ref, axis=1) / np.linalg.norm(ref, axis=1)
        start = clock()
        for _ in range(15):
            H = fft(k)
            pred = np.fft.irfft2(
                np.fft.rfft2(b) * H.conj() / (abs(H) ** 2 + 0.003)
            ).clip(0, 1)
        wall = (clock() - start) / 15 / len(ref)
        psnr = -10 * np.log10(((pred - y) ** 2).mean((1, 2)))
        yield dict(
            seed=seed,
            method=m,
            l2=err.mean(),
            psnr=psnr.mean(),
            bytes=size,
            build_s=build,
            cold_s=cold,
            image_s=wall,
            fft96=3,
            updates=0,
            train=len(x) if m == "oracle" else len(x[::2]),
            test=len(ref),
            sha256=h,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    x, c = load(mode == "fresh")
    print(x.shape, c)
    rows = [
        r
        for s in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]
        for r in run(s, x, c)
    ]
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in sorted(set(r["method"] for r in rows)):
        print(
            m,
            *[
                round(mean(r[k] for r in rows if r["method"] == m), 7)
                for k in ["l2", "psnr", "bytes", "image_s"]
            ],
        )
