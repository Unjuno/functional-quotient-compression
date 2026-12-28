import numpy as np, json, sys, time, csv, hashlib
from pathlib import Path

modes = ["shared", "private", "int8", "rank2", "rank3", "half", "mirror"]
rad = np.r_[np.linspace(0.5, 3.2, 16), 0.18].astype("f")


def features(x, r):
    if not len(r):
        return np.stack(
            [np.rot90(x, -i, (1, 2)).reshape(len(x), 16) for i in range(4)], 1
        )
    return (
        x[:, :, None]
        * np.exp(-0.5 * ((np.linalg.norm(x, axis=1)[:, None] - r[:-1]) / r[-1]) ** 2)[
            :, None, :
        ]
    )


def quant(a):
    s = np.maximum(abs(a).max(0), 1e-10) / 127
    return [s, np.rint(a / s).astype("i1")]


def fit(m, r, x, y):
    w = np.linalg.lstsq(features(x, r).reshape(-1, 16), y.reshape(-1, 16), rcond=1e-5)[
        0
    ].T
    if m == "shared":
        p = [w.mean(0, keepdims=True)]
    elif m == "private":
        p = [w]
    elif m == "int8":
        p = quant(w)
    else:
        u, s, v = np.linalg.svd(w, full_matrices=False)
        k = 2 if m == "rank2" else 3
        a = u[:, :k] * s[:k]
        p = [v[:k]] + (
            quant(a) if m == "mirror" else [a.astype("e" if m == "half" else "f")]
        )
    p = [r] + p
    h = json.dumps([m, [[a.dtype.char, a.shape] for a in p]]).encode()
    assert len(h) <= 96
    return h.ljust(96) + b"".join(a.tobytes() for a in p)


def decode(b):
    m, s = json.loads(b[:96])
    i = 96
    p = []
    for d, shape in s:
        a = np.frombuffer(b, d, count=int(np.prod(shape)), offset=i).reshape(shape)
        p.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, p[0], p[1:]


def predict(m, r, p, x):
    h = features(x, r)
    if m == "shared":
        return np.broadcast_to(h @ p[0].T, (*h.shape[:2], 16))
    if m == "private":
        return h @ p[0].T
    if m == "int8":
        return h @ (p[0] * p[1]).T
    a = p[1] * p[2] if m == "mirror" else p[1].astype("f", copy=False)
    return (h @ p[0].T) @ a.T


def run(stage):
    rows = []
    for seed in [960] if stage == "development" else [96001, 96002, 96003]:
        rng = np.random.default_rng(seed)
        for domain, r, shape in [("vision", rad[:0], (4, 4)), ("edge", rad, (3,))]:
            x = rng.normal(size=(1280, *shape)).astype("f")
            x[256:] *= 1.25
            h = x[256:]
            for kind, w in [
                (
                    "structured",
                    rng.normal(size=(16, 3)) @ rng.normal(size=(3, 16))
                    + 0.1 * rng.normal(size=(16, 16)),
                ),
                ("full", rng.normal(size=(16, 16))),
            ]:
                y = features(x, r) @ w.astype("f").T
                for m in modes:
                    start = time.perf_counter()
                    b = fit(m, r, x[:256], y[:256])
                    fit_s = time.perf_counter() - start
                    args = decode(b)
                    z = predict(*args, h)
                    assert np.array_equal(z, predict(*decode(bytes(bytearray(b))), h))
                    if len(r):
                        rot = np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1]], dtype="f")
                        a = h @ rot
                        expected = rot.T @ z
                    else:
                        a = np.rot90(h, 1, (1, 2))
                        expected = np.roll(z, 1, axis=1)
                    eq = np.linalg.norm(predict(*args, a) - expected) / np.linalg.norm(
                        z
                    )
                    e = np.linalg.norm(
                        (z - y[256:]).reshape(-1, 16), axis=0
                    ) / np.linalg.norm(y[256:].reshape(-1, 16), axis=0)
                    start = time.perf_counter()
                    for _ in range(30):
                        predict(*args, h)
                    us = (time.perf_counter() - start) * 1e6 / 30720
                    rows.append(
                        dict(
                            seed=seed,
                            domain=domain,
                            kind=kind,
                            mode=m,
                            bytes=len(b),
                            retained=int(sum(e < 0.15)),
                            error=float(e.mean()),
                            cov=float(eq),
                            train=256,
                            test=1024,
                            updates=0,
                            solves=1,
                            fit_s=fit_s,
                            us=us,
                            head_mac=z.shape[1]
                            * dict(shared=16, private=256, int8=256, rank2=64).get(
                                m, 96
                            ),
                            sha256=hashlib.sha256(b).hexdigest(),
                            errors=json.dumps(e.tolist()),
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
                        [v[h] for h in ["bytes", "retained", "error", "us"]]
                        for v in rows
                        if v["domain"] == d and v["kind"] == k and v["mode"] == m
                    ],
                    0,
                )
                .round(4)
                .tolist()
                for d in ["vision", "edge"]
                for k in ["structured", "full"]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
