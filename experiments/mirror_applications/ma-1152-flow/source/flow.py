import sys, time, hashlib, csv, json
from pathlib import Path
import numpy as np
from scipy.fft import dct, idct
from scipy.io.wavfile import read

sys.path.insert(0, "../ma-1149-topology/source")
from topology import record

MODES = "none scalar segments full float mirror".split()


def data(k, train=False):
    rows = {}
    for p in sorted(Path("data/VUT_FIT_" + k).rglob("rir.wav")):
        r = record(p)
        if not r:
            continue
        z, q, _, h = r
        key = tuple(q if train else q[3:])
        if key in rows:
            continue
        x = read(p)[1].astype(float)
        y = 10 * np.log10(1e-10 + (x.reshape(32, 500) ** 2).mean(1) / np.mean(x * x))
        rows[key] = (
            np.r_[1, np.log(np.linalg.norm(q[:3] - q[3:])), z[:3] / 5, q / 5],
            y,
            str(p),
            h,
        )
        if len(rows) == 48:
            break
    a, b, p, h = zip(*rows.values())
    return np.stack(a), np.stack(b), dict(zip(p, h))


def ridge(x, y):
    return np.linalg.solve(x.T @ x + 0.1 * np.eye(x.shape[1]), x.T @ y)


def phi(x, t):
    return np.c_[np.ones(len(x)), x, x * t]


def fit(training):
    a, b = [np.vstack([d[i] for d in training]) for i in range(2)]
    w = ridge(a, b)
    e = np.concatenate([y - x @ w - (y - x @ w).mean(0) for x, y, _ in training])
    y = np.tile(e, (16, 1))
    r = np.random.default_rng(1152)
    z = r.normal(size=y.shape) * 5
    t = r.random((len(z), 1))
    v = ridge(phi(z + t * (y - z), t), y - z)
    return w, v


def code(m, d):
    if m == "none":
        return b""
    if m == "scalar":
        return np.array([d.mean()], "<f4").tobytes()
    if m == "full":
        return d.astype("<f4").tobytes()
    if m == "segments":
        v = d.reshape(4, 8).mean(1)
    else:
        v = dct(d, norm="ortho")[:4]
    if m == "float":
        return v.astype("<f4").tobytes()
    return np.rint(v * 4).clip(-127, 127).astype("i1").tobytes()


def pack(m, w, v, d):
    return (
        bytes([1, MODES.index(m)])
        + w.astype("<f4").tobytes()
        + v.astype("<f4").tobytes()
        + code(m, d)
    )


def restore(p):
    m = MODES[p[1]]
    a = np.frombuffer(p, "<f4", 76 * 32, offset=2).reshape(76, 32)
    w, v = a[:11], a[11:]
    b = p[2 + a.nbytes :]
    d = (
        np.frombuffer(b, "i1") * 0.25
        if m in ("segments", "mirror")
        else np.frombuffer(b, "<f4")
    )
    if m == "none":
        d = 0
    if m == "segments":
        d = np.repeat(d, 8)
    if m in ("float", "mirror"):
        d = idct(d, n=32, norm="ortho")

    def predict(q, z):
        x = z.reshape(-1, 32)
        for i in range(8):
            x = x + phi(x, i / 8) @ v / 8
        return (q @ w + d)[:, None] + x.reshape(z.shape)

    return predict


def score(y, s):
    rms = lambda a: np.sqrt((a * a).mean(-1))
    return rms(s - y[:, None]).mean() - 0.5 * rms(
        s[:, :, None] - s[:, None]
    ).mean(), rms(s.mean(1) - y).mean()


def run(stage):
    dev = stage == "development"
    training = [data(k, True) for k in ("L207", "D105", "E112")]
    start = time.perf_counter()
    w, v = fit(training)
    shared = time.perf_counter() - start
    rows = []
    inputs = [d[2] for d in training]
    for k in ["L212"] if dev else ["L227", "Q301"]:
        a, b, h = data(k)
        inputs.append(h)
        for seed in [1152] if dev else [115201, 115202, 115203]:
            rng = np.random.default_rng(seed)
            j = rng.permutation(len(a))
            c, j = j[:4], j[4:20]
            z = rng.normal(size=(16, 8, 32)) * 5
            for m in MODES:
                start = time.perf_counter()
                p = pack(m, w, v, (b[c] - a[c] @ w).mean(0))
                fit_s = time.perf_counter() - start
                f = restore(p)
                s = f(a[j], z)
                np.testing.assert_array_equal(s, restore(bytes(bytearray(p)))(a[j], z))
                start = time.perf_counter()
                for _ in range(20):
                    f(a[j], z)
                us = (time.perf_counter() - start) * 1e6 / 320
                e, r = score(b[j], s)
                rows.append(
                    dict(
                        room=k,
                        seed=seed,
                        mode=m,
                        bytes=len(p),
                        code_B=len(p) - 9730,
                        nfe=8,
                        mac_query=11 * 32 + 8 * 8 * 65 * 32,
                        train=144,
                        context=4,
                        test=16,
                        solves=2,
                        shared_s=shared,
                        fit_s=fit_s,
                        us=us,
                        energy=e,
                        rmse=r,
                        sha256=hashlib.sha256(p).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(
        json.dumps(dict(inputs=inputs, rows=rows), indent=2)
    )
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in MODES:
        print(
            m,
            np.mean(
                [
                    [r[k] for k in ("bytes", "us", "energy", "rmse")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
