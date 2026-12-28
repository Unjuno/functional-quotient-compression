import numpy as np, sys, time, json, csv, hashlib
from pathlib import Path
from netCDF4 import Dataset
from fetch import fetch, root

modes = ["nearest", "linear", "aligned", "raw8", "mirror", "order14"]


def harmonics(x, k):
    a = np.deg2rad(np.asarray(x)[..., None]) * np.arange(1, k + 1)
    return np.concatenate([np.ones_like(a[..., :1]), np.cos(a), np.sin(a)], -1)


def shift(x, d):
    return np.fft.irfft(
        np.fft.rfft(x) * np.exp(-2j * np.pi * d[..., None] * np.fft.rfftfreq(256))
    )


def pack(m, x):
    k = dict(raw8=8, mirror=8, order14=14).get(m, 0)
    align = m in ("aligned", "mirror", "order14")
    if align:
        d = abs(x).argmax(-1) - 64
        x = np.concatenate([shift(x, -d), d[..., None]], -1)
    a = x.reshape(36, -1)
    if k:
        a = np.linalg.lstsq(harmonics(np.arange(36) * 10, k), a, rcond=None)[0]
    return (
        json.dumps([m, k, align, 48000, 36, 256, 64]).encode().ljust(128)
        + a.astype("<f4").tobytes()
    )


def decode(b):
    m, k, align, *_ = json.loads(b[:128])
    return m, k, align, np.frombuffer(b[128:], "<f4").reshape(-1, 2 * (256 + align))


def update(m, k, align, a, t):
    if k:
        x = harmonics(t, k) @ a
    elif m == "nearest":
        x = a[int(t / 10 + 0.5) % 36]
    else:
        j = int(t / 10)
        f = t / 10 - j
        x = (1 - f) * a[j % 36] + f * a[(j + 1) % 36]
    x = x.reshape(2, -1)
    return shift(x[:, :256], x[:, 256]) if align else x


def cues(x):
    return np.diff(abs(x).argmax(-1), axis=-1).flatten() / 48e-3, np.diff(
        10 * np.log10((x * x).sum(-1)), axis=-1
    ).flatten()


def run(stage):
    rows = []
    prov = []
    for i in [1] if stage == "development" else range(55, 61):
        prov.append(fetch(i))
        with Dataset(root / f"full{i}.sofa") as f:
            pos = np.asarray(f["SourcePosition"][:])
            j = np.where(pos[:, 1] == 0)[0]
            j = j[np.argsort(pos[j, 0])]
            assert (
                np.allclose(pos[j, 0], np.arange(72) * 5)
                and f["Data.SamplingRate"][0] == 48000
            )
            x = np.asarray(f["Data.IR"][:])[j]
        ref = x[1::2]
        for m in modes:
            start = time.perf_counter()
            b = pack(m, x[::2])
            fit = time.perf_counter() - start
            args = decode(b)
            z = np.stack([update(*args, t) for t in range(5, 360, 10)])
            assert np.array_equal(z[0], update(*decode(bytes(bytearray(b))), 5))
            ts = []
            track = []
            for t in np.arange(500) * 0.72:
                start = time.perf_counter_ns()
                v = update(*args, t)
                ts.append((time.perf_counter_ns() - start) / 1000)
                track.append(v)
            a, c = cues(np.stack(track))
            u, v = cues(ref)
            w, y = cues(z)

            def spec(h):
                return np.fft.rfft(h)[..., 2:107]

            e = 20 * np.log10((abs(spec(z)) + 1e-7) / (abs(spec(ref)) + 1e-7))
            phase = np.angle((spec(z) * spec(ref).conj())[..., :31])
            rows.append(
                dict(
                    listener=i,
                    mode=m,
                    bytes=len(b),
                    lsd=float(np.sqrt((e * e).mean(-1)).mean()),
                    itd_us=float(abs(w - u).mean()),
                    ild_db=float(abs(y - v).mean()),
                    phase=float(abs(phase).mean()),
                    jump_itd=float(np.percentile(abs(np.diff(a)), 95)),
                    jump_ild=float(np.percentile(abs(np.diff(c)), 95)),
                    us=float(np.median(ts)),
                    p95=float(np.percentile(ts, 95)),
                    train=36,
                    test=36,
                    updates=0,
                    poses=500,
                    fit_s=fit,
                    coefficients=args[3].size,
                    sha256=hashlib.sha256(b).hexdigest(),
                )
            )
    Path("runs/" + stage + ".json").write_text(
        json.dumps(dict(rows=rows, provenance=prov), indent=2)
    )
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            np.mean(
                [
                    [
                        v[h]
                        for h in [
                            "bytes",
                            "lsd",
                            "itd_us",
                            "ild_db",
                            "phase",
                            "jump_itd",
                            "jump_ild",
                            "p95",
                        ]
                    ]
                    for v in rows
                    if v["mode"] == m
                ],
                0,
            )
            .round(4)
            .tolist(),
        )


if __name__ == "__main__":
    run(sys.argv[1])
