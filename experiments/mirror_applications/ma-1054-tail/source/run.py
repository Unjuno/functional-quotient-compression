import numpy as np, time, json, sys, csv, hashlib
from scipy.special import stdtrit
from scipy.signal import lfilter
from model import t, load, file, Path

u = np.arange(1, 100) / 100
clock = time.perf_counter


@t.inference_mode()
def data(model, seed, n):
    x = np.random.default_rng(seed).lognormal(0, 0.7, (2 * n, 1125)) - np.exp(0.245)
    x[n:] *= -1
    x = lfilter([1], [1, -0.65], x, axis=1)
    a = t.tensor(x[:, :-1], dtype=t.float32)
    (df, mu, s), loc, scale = model(
        a, t.ones_like(a), t.zeros(2 * n, 1124, 6), t.zeros(2 * n, 1, 6)
    )
    z = stdtrit(df[:, -1:].numpy(), u)
    return x[:, -1:], (mu[:, -1:] * scale + loc).numpy(), (s[:, -1:] * scale).numpy(), z


def loss(y, q):
    return 2 * np.maximum((y - q) * u, (y - q) * (u - 1))


def fit(d):
    y, b, s, z = d
    costs = np.stack(
        [
            loss(y, b + s * z * k).reshape(2, -1, 99).mean(1)
            for k in np.arange(4, 25) / 10
        ]
    )
    best = lambda a: (a.argmin(0) + 4) / 10
    return dict(
        native=[],
        global_scale=[best(costs.mean((1, 2)))],
        family=best(costs.mean(2)),
        mirror=np.stack(
            [best(costs[:, :, :49].mean(2)), best(costs[:, :, 50:].mean(2))], 1
        ),
        split=np.stack(
            [best(costs[:, :, :49].mean(2)), best(costs[:, :, 50:].mean(2))], 1
        ),
        empirical=np.quantile(((y - b) / s).reshape(2, -1), u, axis=1).T,
    )


def predict(blob, d):
    m, shape = json.loads(blob[:64])
    p = np.frombuffer(blob, "f", offset=64).reshape(shape)
    y, b, s, z = d
    i = np.arange(len(y)) // (len(y) // 2)
    if m == "empirical":
        return b + s * p[i]
    if m == "mirror":
        return b + s * z * p[i[:, None], (u > 0.5).astype(int)]
    if m == "split":
        return b + s * (np.minimum(z, 0) * p[i, :1] + np.maximum(z, 0) * p[i, 1:])
    k = 1 if m == "native" else p if m == "global_scale" else p[i, None]
    return b + s * z * k


def run(stage):
    model = load()
    start = clock()
    params = fit(data(model, 105400, 256))
    fit_s = clock() - start
    rows = []
    for seed in [1054] if stage == "development" else [105401, 105402, 105403]:
        start = clock()
        d = data(model, seed, 128)
        forward = clock() - start
        for m, v in params.items():
            p = np.asarray(v, "f")
            blob = json.dumps([m, p.shape]).encode().ljust(64) + p.tobytes()
            start = clock()
            q = predict(blob, d)
            wall = clock() - start
            assert np.array_equal(q, predict(bytes(bytearray(blob)), d))
            c = (d[0] <= q).reshape(2, 128, 99).mean(1)
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    crps=loss(d[0], q).mean(),
                    tail=abs(c[:, [4, 94]] - [0.05, 0.95]).mean(),
                    coverage=(c[:, 94] - c[:, 4]).mean(),
                    cross=int((np.diff(q) < 0).sum()),
                    bytes=file.stat().st_size + len(blob),
                    code=len(blob),
                    fit_s=fit_s,
                    forward_s=forward,
                    decode_s=wall,
                    tokens=8192,
                    updates=0,
                    sha=hashlib.sha256(blob).hexdigest(),
                )
            )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for m in params:
        print(
            m,
            np.mean(
                [
                    [
                        r[k]
                        for k in (
                            "crps",
                            "tail",
                            "coverage",
                            "cross",
                            "bytes",
                            "forward_s",
                        )
                    ]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    run(sys.argv[1])
