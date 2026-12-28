from pathlib import Path
from statistics import mean
from time import perf_counter as clock
from scipy.io.wavfile import read
import numpy as np, sys, json, hashlib, csv

N = 8192


def load(room, channel=0):
    angles = []
    signals = []
    for f in sorted(Path("data").glob("*_" + room + "_imp*.wav")):
        rate, a = read(f)
        assert rate == 16000
        x = a[:N, channel].astype(float)
        signals.append(np.pad(x / np.linalg.norm(x), (0, N - len(x))))
        angles.append(int(f.stem[-3:]))
    return np.array(angles, "<u2"), np.array(signals, "<f4")


def db(x):
    return 20 * np.log10(np.maximum(abs(np.fft.rfft(x)), 1e-5))


def nearest(a, q):
    return abs(a.astype(float)[None] - q.astype(float)[:, None]).argmin(1)


def split(seed):
    i = np.arange(9)
    j = np.random.default_rng(seed).integers(3, size=3) + np.arange(3) * 3
    return j, np.delete(i, j)


def fit(m, angles, bank, a, x):
    if m in ["nearest", "interp"]:
        return [a, x]
    base = [angles, bank]
    if m == "mean":
        return base
    errors = db(x) - db(bank[:, nearest(angles, a)])
    j = np.mean(errors**2, axis=(1, 2)).argmin()
    base.append(np.array([j], "u1"))
    if m == "retrieve":
        return base
    d = errors[j].mean(0)
    if m == "dense":
        return base + [d]
    g = np.array([d.mean()])
    if m == "gain":
        return base + [g]
    i = np.argsort(abs(d - g))[-64:].astype("<u2")
    return base + [g, i, d[i] - g]


def render(m, state, q):
    a, x, *rest = state
    ids = nearest(a, q)
    if m == "nearest":
        return x[ids]
    if m == "interp":
        right = np.searchsorted(a, q).clip(1, len(a) - 1)
        left = right - 1
        w = ((q.astype(float) - a[left]) / (a[right] - a[left])).clip(0, 1)[:, None]
        return x[left] * (1 - w) + x[right] * w
    if m == "mean":
        return x[:, ids].mean(0)
    y = x[rest[0][0], ids]
    if m == "retrieve":
        return y
    delta = np.broadcast_to(rest[1], (N // 2 + 1,)).copy()
    if m == "view":
        delta[rest[2]] += rest[3]
    return np.fft.irfft(np.fft.rfft(y) * 10 ** (delta / 20))


def codec(m, state):
    arrays = [a.astype("<f4") if a.dtype.kind == "f" else a for a in state]
    header = json.dumps(
        [m, 16000, N, [(a.dtype.str, a.shape) for a in arrays]]
    ).encode()
    assert len(header) <= 256
    b = header.ljust(256) + b"".join(a.tobytes() for a in arrays)
    op, _, _, spec = json.loads(b[:256])
    i = 256
    out = []
    for dtype, shape in spec:
        a = np.frombuffer(b, dtype, np.prod(shape), i).reshape(shape)
        i += a.nbytes
        out.append(a)
    assert i == len(b) and all(np.array_equal(a, c) for a, c in zip(arrays, out))
    bank = 0 if m in ["nearest", "interp"] else sum(a.nbytes for a in arrays[:2])
    return op, out, len(b), bank, hashlib.sha256(b).hexdigest()


def field(x):
    e = x.astype(float) ** 2
    decay = np.cumsum(e[:, ::-1], 1)[:, ::-1]
    decay = 10 * np.log10(np.maximum(decay / decay[:, :1], 1e-10))

    def cross(v):
        return np.argmax(np.column_stack([decay <= v, np.ones(len(x))]), 1)

    rt = 3 * (cross(-25) - cross(-5)) / 16000
    t = np.arange(N)[None, :] - abs(x).argmax(1)[:, None]

    def ratio(mask):
        return 10 * np.log10(((e * mask).sum(1) + 1e-12) / ((e * ~mask).sum(1) + 1e-12))

    return rt, ratio(abs(t) <= 40), ratio(t <= 800), decay[:, :3200].clip(-60, 0)


def metrics(y, x):
    a, b = field(y), field(x)
    dif = [float(np.mean(abs(v - w))) for v, w in zip(a, b)]
    return dict(
        lsd=float(np.sqrt(np.mean((db(y) - db(x)) ** 2, axis=1)).mean()),
        wave=float(np.linalg.norm(y - x, axis=1).mean()),
        phase=float(np.cos(np.angle(np.fft.rfft(y)) - np.angle(np.fft.rfft(x))).mean()),
        rt60=dif[0],
        drr=dif[1],
        c50=dif[2],
        decay=dif[3],
    )


def run(seed, room):
    a, bank = zip(*(load(n) for n in ["ane", "e1b", "e1c"]))
    assert all(np.array_equal(s, a[0]) for s in a)
    bank = np.stack(bank)
    angles, x = load(room)
    assert len(x) == 9
    j, k = split(seed)
    for m in ["retrieve", "gain", "view", "dense", "nearest", "interp", "mean"]:
        start = clock()
        state = fit(m, a[0], bank, angles[j], x[j])
        elapsed = clock() - start
        op, out, size, cost, digest = codec(m, state)
        start = clock()
        for _ in range(30):
            y = render(op, out, angles[k])
        wall = (clock() - start) / 180
        np.testing.assert_allclose(y, render(m, state, angles[k]), atol=1e-5)
        yield dict(
            seed=seed,
            method=m,
            **metrics(y, x[k]),
            bytes=size,
            bank=cost,
            room_bytes=size - cost - 256,
            enroll_input_bytes=x[j].nbytes + angles[j].nbytes,
            adapt_s=elapsed,
            render_s=wall,
            fft_per_render=2 if m in ["view", "gain", "dense"] else 0,
            updates=0,
            enroll=3,
            test=6,
            sha256=digest,
        )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = [
        r
        for seed in json.loads(Path("PROTOCOL.json").read_text())[mode][
            "worlds_or_seeds"
        ]
        for r in run(seed, "ofc" if mode == "fresh" else "e2a")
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
                round(mean(r[k] for r in rows if r["method"] == m), 6)
                for k in ["lsd", "wave", "rt60", "bytes", "room_bytes", "render_s"]
            ],
        )
