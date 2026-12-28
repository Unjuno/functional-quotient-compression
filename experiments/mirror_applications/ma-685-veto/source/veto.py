import numpy as np
from pathlib import Path
import sys, time, json, hashlib, csv

MODES = "always threshold margin soft dual project mirror".split()


def unit(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def world(seed):
    r = np.random.default_rng(seed)
    a = unit(r.normal(size=(32, 32)))
    b = r.normal(size=a.shape)
    b = 0.75 * a + np.sqrt(1 - 0.75**2) * unit(b - a * (a * b).sum(1, keepdims=True))
    k = np.vstack([a, b])
    v = unit(r.normal(size=k.shape))
    ids = np.arange(512) % 64
    q = np.vstack(
        [
            unit(k[ids] + r.normal(0, 0.08, (512, 32))),
            unit(unit(a + b)[ids % 32] + r.normal(0, 0.08, (512, 32))),
            unit(r.normal(size=(512, 32))),
        ]
    )
    return k, v, q, v[ids], ids


def pack(m, k, v):
    return (
        bytes([1, MODES.index(m)])
        + np.array([0.55, 0.12], "<f4").tobytes()
        + np.vstack([k, v] + ([v * 0] if m == "dual" else [])).astype("<f4").tobytes()
    )


def restore(p):
    m = MODES[p[1]]
    t, h = np.frombuffer(p, "<f4", 2, 2)
    k, v, *rest = np.frombuffer(p, "<f4", offset=10).reshape(-1, 64, 32)

    def f(x):
        scores = x @ k.T
        i, j = np.argsort(-scores, axis=1)[:, :2].T
        a, b = scores[np.arange(len(x)), i], scores[np.arange(len(x)), j]
        ok = a >= t
        if m == "always":
            g = np.ones(len(x))
        elif m == "threshold":
            g = ok
        elif m in ("margin", "dual"):
            g = ok & ((a - b) >= h)
        elif m == "soft":
            g = ok * np.clip((a - b) / h, 0, 1)
        else:
            z = x - (2 if m == "mirror" else 1) * b[:, None] * k[j]
            val = (z * k[i]).sum(1) / np.maximum(a, 1e-8)
            g = ok * np.where(a - b >= h, 1, val.clip(0, 1))
        out = v[i] * g[:, None]
        if m == "dual":
            out += rest[0][i] * (~g[:, None])
        return out, i, g

    return f


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [685] if dev else [68501, 68502, 68503]:
        k, v, x, y, ids = world(seed)
        for m in MODES:
            p = pack(m, k, v)
            f = restore(p)
            out, i, g = f(x)
            np.testing.assert_array_equal(out, restore(bytes(bytearray(p)))(x)[0])
            start = time.perf_counter()
            for _ in range(20):
                f(x)
            us = (time.perf_counter() - start) * 1e6 / 20 / len(x)
            err = lambda z: np.mean(np.sum(z * z, axis=1))
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=len(p),
                    train=0,
                    updates=0,
                    test=len(x),
                    mac=2048 + 32 * (m in ("mirror", "project")),
                    us=us,
                    edit=err(out[:512] - y),
                    wrong=np.mean((i[:512] != ids) & (g[:512] > 0)),
                    ambiguous=err(out[512:1024]),
                    unrelated=err(out[1024:]),
                    sha256=hashlib.sha256(p).hexdigest(),
                )
            )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2, default=float))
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
                    [
                        r[k]
                        for k in (
                            "bytes",
                            "us",
                            "edit",
                            "wrong",
                            "ambiguous",
                            "unrelated",
                        )
                    ]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            )
            .round(6)
            .tolist(),
        )


if __name__ == "__main__":
    main(sys.argv[1])
