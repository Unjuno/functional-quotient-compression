import numpy as np
import sys, json, csv, time, hashlib
from pathlib import Path

MODES = "rome memit svd fisher clamp mask mirror".split()


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def world(seed):
    r = np.random.default_rng(seed)
    a = unit(r.normal(size=(32, 32)))
    b = r.normal(size=a.shape)
    k = np.vstack(
        [
            a,
            0.75 * a
            + np.sqrt(1 - 0.75**2) * unit(b - a * (b * a).sum(1, keepdims=True)),
        ]
    ).astype("<f4")
    ids = np.arange(64).repeat(32)
    return k, ids, r.normal(size=(len(ids), 32)).astype("<f4")


def pack(m, k, active=True):
    head = (
        bytes([1, MODES.index(m), int(active)])
        + bytes(range(8))
        + np.array([0.35, 0.6], "<f4").tobytes()
        + k.tobytes()
    )
    x = k[:8].astype(float)
    if m not in MODES[:4]:
        return head
    if m == "rome":
        return head
    f = np.eye(32)
    if m == "fisher":
        f = np.linalg.inv(k[8:].T @ k[8:] + 0.01 * f)
    d = -f @ x.T @ np.linalg.inv(x @ f @ x.T)
    if m == "svd":
        u, s, v = np.linalg.svd(d, full_matrices=False)
        return (
            head
            + (u[:, :4] * s[:4]).astype("<f4").tobytes()
            + v[:4].astype("<f4").tobytes()
        )
    return head + d.astype("<f4").tobytes()


def restore(p):
    m = MODES[p[1]]
    idx = list(p[3:11])
    t, h = np.frombuffer(p, "<f4", 2, 11)
    k = np.frombuffer(p, "<f4", 2048, 19).reshape(64, 32)
    d = np.frombuffer(p, "<f4", offset=8211)

    def change(s, x, raw, sign):
        a = s[:, idx]
        if m == "mirror":
            a = np.where(raw[:, idx] > h, 2 * t - a, a)
        elif m == "clamp":
            a = np.where(raw[:, idx] > h, np.nextafter(t, np.float32(0)), a)
        elif m == "mask":
            a = np.zeros_like(a)
        elif m == "rome":
            a = a - sign * raw[:, idx]
        elif m == "svd":
            a = a + sign * ((x @ d[:128].reshape(32, 4)) @ d[128:].reshape(4, 8))
        else:
            a = a + sign * (x @ d.reshape(32, 8))
        s[:, idx] = a

    def run(x, cycles=0):
        raw = x @ k.T
        s = raw.copy()
        if p[2]:
            for _ in range(cycles or 1):
                change(s, x, raw, 1)
                if cycles:
                    if m in ("clamp", "mask"):
                        s = raw.copy()
                    else:
                        change(s, x, raw, -1)
        return s

    return run


def recall(s):
    return np.where(s.max(1) > 0.35, s.argmax(1), -1)


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [843] if dev else [84301, 84302, 84303]:
        k, ids, eps = world(seed)
        for noise in [0.06, 0.12]:
            x = unit(k[ids] + noise * eps)
            raw = x @ k.T
            near = (ids >= 32) & (ids < 40)
            far = (ids >= 8) & ~near
            target = (ids < 8) & (recall(raw) == ids)
            for m in MODES:
                start = time.perf_counter()
                p = pack(m, k)
                fit_s = time.perf_counter() - start
                f = restore(p)
                s = f(x)
                np.testing.assert_array_equal(s, restore(bytes(bytearray(p)))(x))
                cycle = abs(f(x, 10) - raw).max()
                start = time.perf_counter()
                for _ in range(20):
                    f(x)
                us = (time.perf_counter() - start) * 1e6 / (20 * len(x))

                def audit(i):
                    return float(np.mean((s[i] - raw[i]) ** 2)), float(
                        np.mean(recall(raw[i]) == ids[i])
                        - np.mean(recall(s[i]) == ids[i])
                    )

                a, b = audit(near)
                c, d = audit(far)
                rows.append(
                    dict(
                        seed=seed,
                        noise=noise,
                        mode=m,
                        bytes=len(p),
                        fit_s=fit_s,
                        us=us,
                        mac=2048 + dict(memit=256, fisher=256, svd=160).get(m, 0),
                        updates=0,
                        test=len(x),
                        target_n=int(target.sum()),
                        residual=float(np.mean(recall(s[target]) == ids[target])),
                        near_mse=a,
                        near_drop=b,
                        far_mse=c,
                        far_drop=d,
                        cycle=float(cycle),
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
            *[
                np.mean(
                    [
                        [
                            r[j]
                            for j in (
                                "bytes",
                                "us",
                                "residual",
                                "near_mse",
                                "near_drop",
                                "far_mse",
                                "cycle",
                            )
                        ]
                        for r in rows
                        if r["mode"] == m and r["noise"] == n
                    ],
                    0,
                )
                .round(8)
                .tolist()
                for n in [0.06, 0.12]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
