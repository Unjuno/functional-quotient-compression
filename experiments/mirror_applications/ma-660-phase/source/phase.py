import numpy as np
import sys, time, hashlib, json, csv
from pathlib import Path

MODES = "identity diagonal tangent complex matrix rank1 angle cross mirror".split()


def stream(seed, kind):
    r = np.random.default_rng(seed)
    x = r.normal(size=(16, 17))
    u = np.linalg.qr(r.normal(size=(17, 17)))[0]
    if kind != "mixed":
        u = np.eye(17)
    seq = [x]
    for _ in range(4):
        h = np.exp(1j * r.uniform(-1.5, 1.5, (16, 8)))
        mag = r.uniform(0.7, 1.3, h.shape)
        if kind == "gain":
            h *= mag
        for _ in range(32):
            a = np.fft.rfft(x @ u)
            a[:, 1:] *= h
            y = np.fft.irfft(a, n=17) @ u.T + r.normal(0, 0.05, x.shape)
            x = y * np.sqrt(17) / np.linalg.norm(y, axis=1, keepdims=True)
            seq.append(x)
    return np.stack(seq)


def init(m):
    w = np.zeros(
        (16, dict(identity=0, diagonal=17, complex=16, matrix=289, rank1=34).get(m, 8)),
        "f4",
    )
    if m == "diagonal":
        w += 1
    if m == "matrix":
        w[:] = np.eye(17).ravel()
    if m == "complex":
        w[:, :8] = 1
    return w


def pack(m, w):
    return (
        bytes([1, MODES.index(m), 17])
        + np.array(0.5, "<f4").tobytes()
        + w.astype("<f4").tobytes()
    )


def restore(p):
    m = MODES[p[1]]
    return (
        m,
        np.frombuffer(p, "<f4", offset=7).reshape(1, -1).copy(),
        float(np.frombuffer(p, "<f4", 1, 3)[0]),
    )


def response(m, w):
    if m == "tangent":
        return 1 + 1j * w
    if m == "complex":
        return w[:, :8] + 1j * w[:, 8:]
    return np.exp(1j * w)


def predict(m, w, x):
    if m == "identity":
        return x
    if m == "diagonal":
        return x * w
    if m == "rank1":
        return x + w[:, :17] * (x * w[:, 17:]).sum(1, keepdims=True)
    if m == "matrix":
        return (w.reshape(-1, 17, 17) @ x[:, :, None])[:, :, 0]
    a = np.fft.rfft(x)
    a[:, 1:] *= response(m, w)
    return np.fft.irfft(a, n=17)


def update(m, w, x, y, z, lr):
    if m == "identity":
        return
    if m == "diagonal":
        w += lr * (y - z) * x / (x * x + 0.1)
        return
    if m == "rank1":
        w[:, :17] = y - x
        w[:, 17:] = x / (np.sum(x * x, 1, keepdims=True) + 0.1)
        return
    if m == "matrix":
        w += lr * (
            (y - z)[:, :, None]
            * x[:, None, :]
            / (np.sum(x * x, 1)[:, None, None] + 0.1)
        ).reshape(len(x), -1)
        return
    a = np.fft.rfft(x)[:, 1:]
    b = np.fft.rfft(y)[:, 1:]
    h = response(m, w)
    d = lr * (b - h * a) * a.conj() / (abs(a) ** 2 + 0.1)
    if m == "complex":
        w[:, :8] += d.real
        w[:, 8:] += d.imag
    elif m == "tangent":
        w += d.imag
    elif m == "cross":
        w[:] = np.angle(b * a.conj())
    elif m == "angle":
        w += np.imag(d * h.conj())
    else:
        w[:] = np.angle(h + d)


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [660] if dev else [66001, 66002, 66003]:
        for kind in ["aligned", "gain", "mixed"]:
            a = stream(seed, kind)
            for m in MODES:
                w = init(m)
                errors = []
                t = time.perf_counter()
                for x, y in zip(a, a[1:]):
                    z = predict(m, w, x)
                    errors.append(np.mean((z - y) ** 2))
                    update(m, w, x, y, z, 0.5)
                us = (time.perf_counter() - t) * 1e6 / 2048
                p = pack(m, w[0])
                name, r, lr = restore(p)
                np.testing.assert_array_equal(
                    predict(name, r, a[-1, :1]), predict(m, w[:1], a[-1, :1])
                )
                rows.append(
                    dict(
                        seed=seed,
                        kind=kind,
                        mode=m,
                        bytes=len(p),
                        state_B=w.shape[1] * 4,
                        steps=128,
                        streams=16,
                        updates=128 * int(m != "identity"),
                        real_fft_step=4 if m in MODES[2:4] + MODES[6:] else 0,
                        matrix_mac=289 if m == "matrix" else 0,
                        us=us,
                        nmse=np.mean(errors),
                        early=np.mean(np.array(errors).reshape(4, 32)[1:, :8]),
                        sha256=hashlib.sha256(p).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in MODES:
        print(
            m,
            len(pack(m, init(m)[0])),
            *[
                np.mean(
                    [
                        [r[k] for k in ("nmse", "early", "us")]
                        for r in rows
                        if r["mode"] == m and r["kind"] == kind
                    ],
                    0,
                )
                .round(4)
                .tolist()
                for kind in ["aligned", "gain", "mixed"]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
