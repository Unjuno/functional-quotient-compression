import sys, csv, hashlib, time, json
from pathlib import Path
import numpy as np
from scipy.io.wavfile import read

sys.path.insert(0, "../ma-1149-topology/source")
from topology import record

MODES = "direct mean private raw projected nearest mirror".split()


def delay(q):
    return np.ceil(np.linalg.norm(q[:, :3] - q[:, 3:6], axis=1) * 16000 / 343).astype(
        int
    )


def data(k):
    rows = {}
    for p in sorted(Path("data/VUT_FIT_" + k).rglob("rir.wav")):
        r = record(p)
        if not r:
            continue
        z, x, _, h = r
        if rows and not np.array_equal(x[:3], next(iter(rows.values()))[0][:3]):
            continue
        if tuple(x) in rows:
            continue
        y = read(p)[1][:4096].astype(float)
        rows[tuple(x)] = (np.r_[x, z[:3]], y / np.sum(abs(y)), str(p), h)
    q, y, p, h = zip(*rows.values())
    return np.stack(q), np.stack(y), dict(zip(p, h))


def align(q, y):
    return np.stack([v[t : t + 2048] for t, v in zip(delay(q), y)])


def features(q):
    return np.c_[np.ones(len(q)), q[:, 3:6] / q[:, 6:]]


def fit(m, q, y, b):
    a = align(q, y)
    x = features(q)
    w = np.linalg.solve(x.T @ x + 0.1 * np.eye(4), x.T @ a)
    return dict(
        direct=[np.array([a[:, 0].mean()])],
        mean=[a.mean(0)],
        private=[w],
        projected=[w],
        nearest=[q[:, 3:6], a],
        raw=[w @ b.T],
        mirror=[w @ b.T],
    )[m]


def pack(m, b, parts):
    return (
        bytes([1, MODES.index(m), len(parts)])
        + (b.astype("<f4").tobytes() if m in ("raw", "mirror") else b"")
        + b"".join(a.astype("<f4").tobytes() for part in parts for a in part)
    )


def restore(p):
    m = MODES[p[1]]
    d = np.frombuffer(p, "<f4", offset=3)
    if m in ("raw", "mirror"):
        b = d[:16384].reshape(8, -1)
        d = d[16384:]
    d = d.reshape(p[2], -1)

    def render(i, q):
        w = d[i]
        x = features(q)
        if m == "direct":
            a = np.full((len(q), 1), w[0])
        elif m == "mean":
            a = np.tile(w, (len(q), 1))
        elif m == "nearest":
            j = np.linalg.norm(q[:, None, 3:6] - w[:30].reshape(10, 3), axis=2).argmin(
                1
            )
            a = w[30:].reshape(10, -1)[j]
        else:
            a = x @ w.reshape(4, -1)
            if m in ("raw", "mirror"):
                a = a @ b
        if m in ("projected", "nearest", "mirror"):
            a = a / np.maximum(1, abs(a).sum(1, keepdims=True))
        y = np.zeros((len(q), 4096))
        for k, t in enumerate(delay(q)):
            y[k, t : t + a.shape[1]] = a[k]
        return y

    return render


def run(stage):
    dev = stage == "development"
    train = [data(k) for k in ("L207", "D105", "E112")]
    start = time.perf_counter()
    b = np.linalg.svd(
        np.vstack([align(q, y) for q, y, h in train]), full_matrices=False
    )[2][:8].astype("<f4")
    svd = time.perf_counter() - start
    sets = []
    inputs = [h for q, y, h in train]
    for i, k in enumerate(["L212"] if dev else ["L227", "Q301", "L212"]):
        q, y, h = data(k)
        seed = 1153 if dev else 115301 + i
        ids = np.arange(len(q))
        if k == "L212":
            ids = ids[:12] if dev else ids[12:]
        ids = np.random.default_rng(seed).permutation(ids)
        assert len(ids) > 10
        inputs.append({list(h)[j]: list(h.values())[j] for j in ids})
        sets.append((k, seed, q[ids], y[ids]))
    rows = []
    for m in MODES:
        t = time.perf_counter()
        p = pack(m, b, [fit(m, q[:10], y[:10], b) for _, _, q, y in sets])
        fit_s = time.perf_counter() - t
        f = restore(p)
        for i, (k, seed, q, y) in enumerate(sets):
            q, y = q[10:], y[10:]
            z = f(i, q)
            np.testing.assert_array_equal(z, restore(bytes(bytearray(p)))(i, q))
            t = time.perf_counter()
            for _ in range(50):
                f(i, q)
            us = (time.perf_counter() - t) * 1e6 / 50 / len(q)
            q2 = q.copy()
            q2[:, 3] += 0.001
            rows.append(
                dict(
                    room=k,
                    seed=seed,
                    mode=m,
                    total_bytes=len(p),
                    train=10,
                    test=len(q),
                    fit_s_total=fit_s,
                    svd_s=svd if m in ("raw", "mirror") else 0,
                    solves_per_room=1,
                    mac_query=dict(
                        private=8192, projected=8192, raw=16416, mirror=16416
                    ).get(m, 0),
                    us=us,
                    nmse=np.mean(np.sum((y - z) ** 2, 1) / np.sum(y * y, 1)),
                    continuity=np.linalg.norm(f(i, q2) - z)
                    / max(np.linalg.norm(z), 1e-12),
                    pre=np.count_nonzero(z[np.arange(4096) < delay(q)[:, None]]),
                    gain=abs(np.fft.rfft(z)).max(),
                    bound=abs(z).sum(1).max(),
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
                    [r[k] for k in ("total_bytes", "us", "nmse", "continuity", "bound")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
