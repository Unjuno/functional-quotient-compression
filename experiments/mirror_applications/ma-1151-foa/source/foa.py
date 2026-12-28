import numpy as np
import csv, json, sys, time, hashlib
from pathlib import Path

MODES = "frozen scalar rank1 full float walls mirror packed".split()


def room(seed):
    r = np.random.default_rng(seed)
    a = r.uniform([4, 4, 2.5], [10, 9, 4])
    s = r.uniform(0.2, 0.8, 3) * a
    x = r.uniform(0.1, 0.9, (32, 3)) * a
    return np.c_[np.tile(np.r_[a, s], (32, 1)), x], r.uniform(0.25, 0.95, 6)


def paths(q):
    a, s, x = np.split(q, 3, axis=1)
    v = (
        s[:, None]
        - x[:, None]
        + 2
        * np.concatenate(
            [-s[:, :, None] * np.eye(3), (a - s)[:, :, None] * np.eye(3)], 1
        )
    )
    d = np.linalg.norm(v, axis=2)
    u = np.concatenate([np.ones((*d.shape, 1)), v / d[:, :, None]], 2)
    h = (
        np.exp(
            (-2j * np.pi * 50 / 343) * d[:, None, :] * np.arange(1, 33)[None, :, None]
        )
        / d[:, None, :]
    )
    return u, h


def target(q, g):
    u, h = paths(q)
    return (h * g) @ u


def features(q, seed=510):
    u, h = paths(q)
    p = np.random.default_rng(seed).normal(size=(3, 6))
    v = u[:, :, 1:] @ p
    return u, h, np.concatenate([u, np.sin(v), np.cos(v)], 2)


def ridge(x, y):
    x = x.reshape(-1, x.shape[-1])
    y = y.reshape(len(x), -1)
    return np.linalg.solve(
        (x.conj().T @ x).real + 0.01 * np.eye(x.shape[1]), (x.conj().T @ y).real
    )


def base():
    q = []
    y = []
    for seed in np.random.SeedSequence(5100).spawn(16):
        a, g = room(seed)
        q.append(a)
        y.append(target(a, g))
    _, h, v = features(np.vstack(q))
    return ridge(h @ v, np.vstack(y)).astype("<f4")


def design(m, u, h, v, w):
    if m in ("walls", "packed"):
        b = np.broadcast_to(np.eye(6), (len(u), 6, 6))
    else:
        b = u[:, :, : 1 if m == "scalar" else 4]
    return np.einsum("nfp,npc,npk->nfck", h, v @ w, b, optimize=True)


def fit(m, w, q, y):
    if m == "frozen":
        return b""
    u, h, v = features(q)
    e = y - h @ v @ w
    if m in ("rank1", "full"):
        d = ridge(h @ v, e)
        if m == "rank1":
            l, s, r = np.linalg.svd(d, full_matrices=False)
            d = np.r_[l[:, 0] * s[0], r[0]]
    else:
        d = ridge(design(m, u, h, v, w), e)
    if m == "packed":
        return sum(
            (int(i) + 15) << (5 * j)
            for j, i in enumerate(np.rint(d.ravel().clip(-1, 1) * 15))
        ).to_bytes(4, "little")
    if m == "mirror":
        return np.rint(d.clip(-1, 1) * 127).astype("i1").tobytes()
    return d.astype("<f4").tobytes()


def pack(m, w, parts):
    return (
        bytes([1, MODES.index(m), len(parts)])
        + (510).to_bytes(4, "little")
        + w.tobytes()
        + b"".join(parts)
    )


def restore(p):
    m = MODES[p[1]]
    seed = int.from_bytes(p[3:7], "little")
    w = np.frombuffer(p, "<f4", 64, 7).reshape(16, 4)
    ds = np.frombuffer(p, "i1" if m == "mirror" else "<f4", offset=263).reshape(
        p[2], -1
    )

    def predict(i, q):
        u, h, v = features(q, seed)
        d = ds[i]
        if m == "packed":
            d = (
                np.array(
                    [
                        (
                            (
                                int.from_bytes(p[263 + 4 * i : 267 + 4 * i], "little")
                                >> (5 * j)
                            )
                            & 31
                        )
                        - 15
                        for j in range(6)
                    ]
                )
                / 15
            )
        if m == "frozen":
            return h @ v @ w
        if m == "full":
            return h @ v @ (w + d.reshape(w.shape))
        if m == "rank1":
            return h @ v @ (w + np.outer(d[:16], d[16:]))
        return h @ v @ w + design(m, u, h, v, w) @ (d / 127 if m == "mirror" else d)

    return predict


def run(stage):
    dev = stage == "development"
    start = time.perf_counter()
    w = base()
    base_s = time.perf_counter() - start
    rows = []
    for seed in [1151] if dev else [115101, 115102, 115103]:
        data = []
        for child in np.random.SeedSequence(seed).spawn(8):
            q, g = room(child)
            data.append((q, target(q, g)))
        for m in MODES:
            start = time.perf_counter()
            parts = [fit(m, w, q[:8], y[:8]) for q, y in data]
            p = pack(m, w, parts)
            fit_s = time.perf_counter() - start
            f = restore(p)
            errors = []
            phases = []
            times = []
            for i, (q, y) in enumerate(data):
                q, y = q[8:], y[8:]
                z = f(i, q)
                np.testing.assert_array_equal(z, restore(bytes(bytearray(p)))(i, q))
                start = time.perf_counter()
                for _ in range(10):
                    f(i, q)
                times.append((time.perf_counter() - start) * 1e6 / 240)
                errors.append(float(np.sum(abs(y - z) ** 2) / np.sum(abs(y) ** 2)))
                phases.append(
                    float(np.average(abs(np.angle(z * y.conj())), weights=abs(y) ** 2))
                )
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=len(p),
                    adapter_B=len(parts[0]),
                    shared_train=512,
                    calibration=64,
                    test=192,
                    shared_s=base_s,
                    fit_s=fit_s,
                    solves=1 + 8 * (m != "frozen"),
                    paths_bins=192,
                    extra_gain_terms=192
                    * 4
                    * dict(scalar=1, float=4, mirror=4, walls=6, packed=6).get(m, 0),
                    us=np.mean(times),
                    nmse=np.mean(errors),
                    phase=np.mean(phases),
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
            np.mean(
                [
                    [r[k] for k in ("bytes", "us", "nmse", "phase")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
