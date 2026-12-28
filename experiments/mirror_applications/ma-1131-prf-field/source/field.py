import numpy as np, sys, json, csv, hashlib
from pathlib import Path
from time import perf_counter as clock
from statistics import mean

pos = np.indices((5, 5)).reshape(2, -1).T
anchor = (pos % 2 == 0).all(1)
X = np.column_stack([np.ones(25), pos / 2 - 1])


def norm(a):
    a = np.maximum(a, 0)
    return a / a.sum(-1, keepdims=True)


def camera(c):
    fs = sorted(Path("data").glob(f"*-prf-{c}-1-row*.fits"))
    assert len(fs) == 25
    rows = []
    for f in fs:
        b = f.read_bytes()
        i = next(i for i in range(0, 8640, 80) if b[i : i + 8] == b"END     ")
        a = np.frombuffer(b, ">f8", 117**2, (i // 2880 + 1) * 2880).reshape(117, 117)[
            4::9, 4::9
        ]
        assert np.isfinite(a).all() and a.sum() > 0
        rows.append(a.flatten())
    return norm(np.array(rows))


def fit(m, src, a):
    mu = src.mean(0)
    if m == "oracle" or m == "interp":
        return [a]
    if m == "mean":
        return [mu]
    if m == "direct":
        mu = mu.mean(0, keepdims=True)
    v = np.linalg.svd((src - mu).reshape(-1, 169), full_matrices=False)[2][:4]
    z = (a - np.broadcast_to(mu, (25, 169))[anchor]) @ v.T
    return [
        mu,
        v,
        z.mean(0, keepdims=True)
        if m == "constant"
        else np.linalg.lstsq(X[anchor], z, rcond=None)[0],
    ]


def decode(m, x):
    if m == "interp":
        w = np.maximum(1 - abs(pos[:, None] - pos[anchor]) / 2, 0).prod(-1)
        return norm(w @ x[0])
    if len(x) == 1:
        return x[0]
    mu, v, c = x
    return norm(mu + X[:, : len(c)] @ c @ v)


def codec(m, x):
    h = json.dumps(
        dict(
            method=m,
            grid=[5, 5],
            center=6,
            regularization=0.003,
            shapes=[a.shape for a in x],
        )
    ).encode()
    assert len(h) < 256
    b = h.ljust(256) + b"".join(a.astype("<f4").tobytes() for a in x)
    info = json.loads(b[:256])
    i = 256
    out = []
    for s in info["shapes"]:
        out.append(np.frombuffer(b, "<f4", np.prod(s), i).reshape(s))
        i += 4 * np.prod(s)
    assert i == len(b)
    return decode(info["method"], out), len(b), hashlib.sha256(b).hexdigest()


def transfer(k):
    p = np.pad(k.reshape(-1, 13, 13), ((0, 0), (0, 51), (0, 51)))
    return np.fft.rfft2(np.roll(p, (-6, -6), axis=(1, 2)))


def scenes(seed, target):
    rng = np.random.default_rng(seed)
    y = np.zeros((16, 64, 64))
    for a in y:
        for _ in range(24):
            i, j = rng.integers(0, 60, 2)
            h, w = rng.integers(4, 26, 2)
            a[i : i + h, j : j + w] = rng.integers(2)
    noise = rng.normal(0, 0.01, y.shape)
    return y, np.fft.irfft2(np.fft.rfft2(y) * transfer(target)) + noise


def run(seed, src, target):
    ref = target[~anchor]
    y, b = scenes(seed, ref)
    for m in ["view", "constant", "mean", "direct", "interp", "oracle"]:
        start = clock()
        x = fit(m, src, target if m == "oracle" else target[anchor])
        build = clock() - start
        start = clock()
        k, size, digest = codec(m, x)
        cold = clock() - start
        np.testing.assert_allclose(k, decode(m, x), atol=1e-6)
        error = np.linalg.norm(k[~anchor] - ref, axis=1) / np.linalg.norm(ref, axis=1)
        start = clock()
        for _ in range(20):
            H = transfer(k[~anchor])
            out = np.fft.irfft2(
                np.fft.rfft2(b) * H.conj() / (abs(H) ** 2 + 0.003)
            ).clip(0, 1)
        wall = (clock() - start) / 320
        psnr = -10 * np.log10(((out - y) ** 2).mean((1, 2)))
        yield dict(
            seed=seed,
            method=m,
            bytes=size,
            relative_l2=error.mean(),
            psnr=psnr.mean(),
            build_s=build,
            cold_s=cold,
            image_s=wall,
            fft64_per_image=3,
            updates=0,
            source_fields=len(src),
            anchors=25 if m == "oracle" else 0 if m == "mean" else 9,
            test=16,
            sha256=digest,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    n = 4 if mode == "fresh" else 3
    src = np.stack([camera(i) for i in range(1, n)])
    target = camera(n)
    rows = [
        r
        for seed in json.load(open("PROTOCOL.json"))[mode]["worlds_or_seeds"]
        for r in run(seed, src, target)
    ]
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if n == 4:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in sorted(set(r["method"] for r in rows)):
        print(
            m,
            *[
                round(mean(r[key] for r in rows if r["method"] == m), 7)
                for key in ["bytes", "relative_l2", "psnr", "image_s"]
            ],
        )
