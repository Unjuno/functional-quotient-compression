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
    return (
        df[:, -1:].numpy(),
        x[:, -1:],
        (mu[:, -1:] * scale + loc).numpy(),
        (s[:, -1:] * scale).numpy(),
        z,
    )


from scipy.special import stdtr
from run import loss


def mix(df, z, p):
    a, b = np.minimum(0.6 * z, 1.8 * z), np.maximum(0.6 * z, 1.8 * z)
    for j in range(20):
        x = (a + b) / 2
        left = p * stdtr(df, x / 0.6) + (1 - p) * stdtr(df, x / 1.8) < u
        a = np.where(left, x, a)
        b = np.where(left, b, x)
    return (a + b) / 2


def fit(d):
    df, y, b, s, z = d
    h = np.median(s)
    g = (s[:, 0] > h).astype(int)
    tgrid = np.arange(4, 25) / 10
    pgrid = np.arange(11) / 10
    temp = np.stack([loss(y, b + s * k * z).mean(1) for k in tgrid])
    costs = np.stack([loss(y, b + s * mix(df, z, k)).mean(1) for k in pgrid])
    best = lambda grid, r: [grid[r[:, g == i].mean(1).argmin()] for i in range(2)]
    return dict(
        native=[],
        temperature=[h, *best(tgrid, temp)],
        global_mix=[pgrid[costs.mean(1).argmin()]],
        mirror=[h, *best(pgrid, costs)],
        empirical=[
            h,
            *np.concatenate([np.quantile(((y - b) / s)[g == i], u) for i in range(2)]),
        ],
    )


def decode(blob, d):
    df, _, b, s, z = d
    m = blob[:64].strip().decode()
    p = np.frombuffer(blob, "f", offset=64)
    if m == "native":
        return b + s * z
    if m == "global_mix":
        return b + s * mix(df, z, p[0])
    i = (s[:, 0] > p[0]).astype(int)
    if m == "empirical":
        return b + s * p[1:].reshape(2, 99)[i]
    k = p[1 + i, None]
    return b + s * (mix(df, z, k) if m == "mirror" else k * z)


def run(stage):
    model = load()
    start = clock()
    params = fit(data(model, 106000, 256))
    fit_s = clock() - start
    print(params["mirror"], flush=True)
    rows = []
    for seed in [1060] if stage == "development" else [106001, 106002, 106003]:
        start = clock()
        d = data(model, seed, 128)
        forward = clock() - start
        y = d[1]
        g = d[3][:, 0] > params["mirror"][0]
        for m, v in params.items():
            blob = m.encode().ljust(64) + np.asarray(v, "f").tobytes()
            start = clock()
            q = decode(blob, d)
            wall = clock() - start
            assert np.array_equal(q, decode(bytes(bytearray(blob)), d))
            c = np.stack([(y <= q)[g == i].mean(0) for i in range(2)])
            crps = loss(y, q).mean()
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    crps=crps,
                    wql=crps / abs(y).mean(),
                    ece=abs(c - u).mean(),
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
                            "wql",
                            "ece",
                            "cross",
                            "bytes",
                            "forward_s",
                            "decode_s",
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
