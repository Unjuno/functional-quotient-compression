import sys, time, json, csv, hashlib
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read
from scipy.fft import dct, idct

sys.path.insert(0, "../ma-1148-grid/source")
from room import field, db

MODES = "geometry scalar rank1 full nearest segments mirror slope".split()


def data(k):
    rows = {}
    for p in sorted((Path("data") / k).rglob("rir.wav")):
        f = p.with_name("mic_meta.txt")
        d = dict(
            line[4:].split(None, 1)
            for line in f.read_text(errors="replace").splitlines()
            if line.startswith("$Env") and len(line.split()) >= 2
        )

        def vec(s):
            return np.array([float(d[s + j]) for j in ("Depth", "Width", "Height")])

        a, s, x = vec(""), vec("Spk1"), vec("Mic" + d["MicID"])
        if tuple(x) in rows:
            continue
        rate, y = read(p)
        assert rate == 16000
        y = y[:8192].astype(float)
        y /= np.linalg.norm(y)
        rows[tuple(x)] = (
            np.r_[1, np.log(np.linalg.norm(s - x)), a / 5, s / 5, x / 5],
            y,
            str(p),
            hashlib.sha256(f.read_bytes() + p.read_bytes()).hexdigest(),
        )
        if len(rows) == 24:
            break
    assert len(rows) == 24
    q, y, p, h = zip(*rows.values())
    return np.stack(q), np.stack(y), dict(zip(p, h))


def rms(x):
    return 10 * np.log10(np.mean(abs(x) ** 2, -1) + 1e-12)


def target(y):
    return np.c_[
        rms(np.fft.rfft(y)[:, :4096].reshape(-1, 64, 64)), rms(y.reshape(-1, 64, 128))
    ]


def ridge(x, y):
    return np.linalg.solve(x.T @ x + np.eye(11), x.T @ y)


def fit(m, w, c, q, y):
    head = bytes([1, MODES.index(m), len(q)])

    def fp(a):
        return a.astype("<f4").tobytes()

    if m == "nearest":
        return head + fp(q) + fp(y)
    head += fp(w) + fp(c)
    e = target(y) - q @ w
    d = e.mean(0).reshape(2, 64)
    if m == "geometry":
        return head
    if m == "slope":
        return head + fp(
            d @ np.linspace(-1, 1, 64) / np.sum(np.linspace(-1, 1, 64) ** 2)
        )
    if m == "scalar":
        return head + fp(d.mean(1))
    if m == "full":
        return head + fp(d)
    if m == "rank1":
        u, s, v = np.linalg.svd(ridge(q, e), full_matrices=False)
        return head + fp(np.r_[u[:, 0] * s[0], v[0]])
    z = dct(d, norm="ortho")[:, :8] if m == "mirror" else d.reshape(2, 8, 8).mean(2)
    scale = np.maximum(abs(z).max(1), 1e-8) / 127
    return head + fp(scale) + np.rint(z / scale[:, None]).astype("i1").tobytes()


def restore(p):
    m = MODES[p[1]]
    n = p[2]
    a = np.frombuffer(p, "<f4", offset=3)
    if m == "nearest":
        q = a[: 11 * n].reshape(n, 11)
        y = a[11 * n :].reshape(n, 8192)
        return lambda x: y[np.linalg.norm(x[:, None] - q, axis=2).argmin(1)]
    w = a[:1408].reshape(11, 128)
    c = a[1408:9600]
    a = a[9600:]
    diff = 0
    if m == "rank1":
        w = w + np.outer(a[:11], a[11:])
    if m == "slope":
        diff = np.outer(a, np.linspace(-1, 1, 64)).ravel()
    if m == "scalar":
        diff = a.repeat(64)
    if m == "full":
        diff = a
    if m in ("mirror", "segments"):
        z = np.frombuffer(p[-16:], "i1").reshape(2, 8) * a[:2, None]
        diff = (
            idct(z, n=64, norm="ortho") if m == "mirror" else z.repeat(8, 1)
        ).ravel()
    spec = np.fft.rfft(c)
    base = target(c[None])[0, :64]

    def render(x):
        d = x @ w + diff
        s = spec[None, :4096] * np.repeat(10 ** ((d[:, :64] - base) / 20), 64, 1)
        y = np.fft.irfft(np.pad(s, ((0, 0), (0, 1)))).reshape(-1, 64, 128)
        y *= 10 ** ((d[:, 64:] - rms(y)) / 20)[:, :, None]
        y = y.reshape(-1, 8192)
        return y / np.linalg.norm(y, axis=1, keepdims=True)

    return render


def run(stage):
    dev = stage == "development"
    tr = [data("VUT_FIT_" + k) for k in ["L207", "E112", "D105"]]
    inputs = [h for _, _, h in tr]
    start = time.perf_counter()
    w = ridge(
        np.vstack([x for x, y, h in tr]), target(np.vstack([y for x, y, h in tr]))
    )
    shared = time.perf_counter() - start
    rows = []
    for k in ["VUT_FIT_L212"] if dev else ["VUT_FIT_C236", "Hotel_SkalskyDvur_Room112"]:
        x, y, h = data(k)
        inputs.append(h)
        for seed in [1155] if dev else [115501, 115502, 115503]:
            j = np.random.default_rng(seed).permutation(24)
            t = j[8:]
            for n in [1, 4, 8]:
                for m in MODES:
                    a = j[:n]
                    start = time.perf_counter()
                    p = fit(m, w, tr[0][1][0], x[a], y[a])
                    fit_s = time.perf_counter() - start
                    f = restore(p)
                    z = f(x[t])
                    np.testing.assert_array_equal(z, restore(bytes(bytearray(p)))(x[t]))
                    start = time.perf_counter()
                    for _ in range(5):
                        f(x[t])
                    fps = 80 / (time.perf_counter() - start)
                    rt, dr = [
                        np.mean(abs(u - v))
                        for u, v in zip(field(z)[:2], field(y[t])[:2])
                    ]
                    rows.append(
                        dict(
                            room=k,
                            seed=seed,
                            shots=n,
                            mode=m,
                            bytes=len(p),
                            train=72 if m != "nearest" else 0,
                            test=16,
                            solves=int(m != "nearest") + int(m == "rank1"),
                            mac=1408 if m != "nearest" else 0,
                            ifft=int(m != "nearest"),
                            shared_s=shared if m != "nearest" else 0,
                            fit_s=fit_s,
                            fps=fps,
                            lsd=np.sqrt(np.mean((db(y[t]) - db(z)) ** 2, 1)).mean(),
                            rt60=rt,
                            drr=dr,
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
    for n in [1, 4, 8]:
        for m in MODES:
            print(
                n,
                m,
                np.mean(
                    [
                        [r[k] for k in ("bytes", "fps", "lsd", "rt60", "drr")]
                        for r in rows
                        if r["mode"] == m and r["shots"] == n
                    ],
                    0,
                )
                .round(4)
                .tolist(),
            )


if __name__ == "__main__":
    run(sys.argv[1])
