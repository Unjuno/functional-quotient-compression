import numpy as np, time, json, sys, csv, hashlib
from pathlib import Path

modes = ["shared", "gauge", "orbit", "residual", "private"]


def lift(x):
    return np.stack([np.rot90(x, -i, (1, 2)).reshape(len(x), 16) for i in range(4)], 1)


def shift(y, g):
    return np.stack([np.roll(a, int(b), axis=-1) for a, b in zip(y, g)])


def fit(m, x, y):
    g = (
        np.arange(4, dtype=np.uint8)
        if m in ["gauge", "orbit", "residual"]
        else np.zeros(4, dtype=np.uint8)
    )
    z = shift(y, g) if m in ["orbit", "residual"] else y
    w = np.linalg.lstsq(lift(x).reshape(-1, 16), z.reshape(4, -1).T, rcond=None)[0].T
    a = w.mean(0, keepdims=True)
    p = w if m == "private" else np.vstack([a, w - a]) if m == "residual" else a
    return m.encode().ljust(64) + g.tobytes() + p.tobytes()


def decode(b):
    return (
        b[:64].decode().strip(),
        np.frombuffer(b[64:68], dtype=np.uint8).astype(int),
        np.frombuffer(b[68:], dtype=np.float64).reshape(-1, 16),
    )


def predict(m, g, p, x):
    w = p[:1] + p[1:] if m == "residual" else p
    z = (lift(x) @ w.T).transpose(2, 0, 1)
    if m == "private":
        return z
    if len(z) == 1:
        z = np.broadcast_to(z, (4, len(x), 4))
    if m == "shared":
        return z
    v = shift(z, -g)
    return shift(v, g) if m == "gauge" else v


def spread(z):
    return float(np.sqrt(np.mean((z - z.mean(0)) ** 2) / np.mean(z**2)))


def main(stage):
    rows = []
    for seed in [959] if stage == "development" else [95901, 95902, 95903]:
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(1152, 4, 4))
        w = rng.normal(size=(4, 16))
        for kind in ["independent", "geometry"]:
            a = (
                w
                if kind == "independent"
                else np.stack(
                    [np.rot90(w[0].reshape(4, 4), i).flatten() for i in range(4)]
                )
            )
            y = (lift(x) @ a.T).transpose(2, 0, 1)
            for m in modes:
                start = time.perf_counter()
                b = fit(m, x[:128], y[:, :128])
                fit_s = time.perf_counter() - start
                args = decode(b)
                h = x[128:]
                ref = y[:, 128:]
                z = predict(*args, h)
                assert np.array_equal(z, predict(*decode(bytes(bytearray(b))), h))
                counter = predict(*args, np.rot90(h, 1, (1, 2)))
                cov = float(abs(counter - np.roll(z, 1, axis=-1)).max())
                assert cov < 1e-9
                aligned = shift(z, args[1]) if m in ["orbit", "residual"] else z
                start = time.perf_counter()
                for _ in range(100):
                    predict(*args, h)
                us = (time.perf_counter() - start) * 1e6 / 409600
                rows.append(
                    dict(
                        seed=seed,
                        kind=kind,
                        mode=m,
                        bytes=len(b),
                        train_patches=128,
                        test_patches=1024,
                        updates=0,
                        solves=1,
                        fit_s=fit_s,
                        us=us,
                        mac_per_patch_all_tasks=256
                        if m in ["private", "residual"]
                        else 64,
                        error=float(np.linalg.norm(z - ref) / np.linalg.norm(ref)),
                        accuracy=float(((z > 0) == (ref > 0)).mean()),
                        raw=spread(z),
                        aligned=spread(aligned),
                        invariant=spread(np.sqrt((z * z).mean(-1))),
                        cov=cov,
                        sha256=hashlib.sha256(b).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            *[
                np.mean(
                    [
                        [
                            v[h]
                            for h in [
                                "bytes",
                                "error",
                                "accuracy",
                                "raw",
                                "aligned",
                                "invariant",
                                "us",
                            ]
                        ]
                        for v in rows
                        if v["kind"] == u and v["mode"] == m
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for u in ["independent", "geometry"]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
