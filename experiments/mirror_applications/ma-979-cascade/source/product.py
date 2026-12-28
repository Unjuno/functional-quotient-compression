import numpy as np, time, json, sys, csv, hashlib
from pathlib import Path

tau = 2 * np.pi
modes = ["native", "byte", "shared", "merged", "mirror"]


def mean(p, axes):
    return np.angle(np.exp(1j * p).mean(axes))


def pack(m, p):
    k = 8 if m == "byte" else 12
    h = json.dumps([m, k, 8, 8, 0.35]).encode().ljust(96)
    if m == "mirror":
        p = np.stack([mean(p[:, :, 0], 1), mean(p[:, :, 1], 0)])
    if m == "shared":
        p = mean(p, (0, 1))
    if m == "merged":
        p = p.sum(2)
    return (
        h + (np.rint(p / tau * 2**k) % 2**k).astype("u1" if k == 8 else "<u2").tobytes()
    )


def decode(b):
    m, k, *_ = json.loads(b[:96])
    p = np.frombuffer(b[96:], "u1" if k == 8 else "<u2") * tau / 2**k
    if m == "mirror":
        a, c = p.reshape(2, 8, 8)
        return np.stack(np.broadcast_arrays(a[:, None], c[None]), 2)
    if m == "shared":
        return np.broadcast_to(p.reshape(2, 8), (8, 8, 2, 8))
    return p.reshape(8, 8, -1, 8)


def matrix(p):
    x = np.eye(8)
    for i in range(p.shape[2]):
        x = np.fft.fft(np.exp(1j * p[:, :, i, :, None]) * x, axis=-2, norm="ortho")
    return x


def run(stage):
    rows = []
    for seed in [979] if stage == "development" else [97901, 97902, 97903]:
        rng = np.random.default_rng(seed)
        a, c = rng.uniform(0, tau, (2, 8, 8))
        base = np.stack(np.broadcast_arrays(a[:, None], c[None]), 2)
        d = rng.normal(size=base.shape)
        for drift in [0, 0.05, 0.4]:
            p = base + drift * d
            ref = matrix(p)
            for m in modes:
                start = time.perf_counter()
                b = pack(m, p)
                fit = time.perf_counter() - start
                q = decode(b)
                assert np.array_equal(q, decode(bytes(bytearray(b))))
                n = q.shape[2]
                trans = 10 ** (-0.35 * n / 10)
                z = matrix(q)
                start = time.perf_counter()
                for _ in range(100):
                    matrix(decode(b))
                us = (time.perf_counter() - start) * 1e6 / 6400

                def err(x):
                    return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))

                rows.append(
                    dict(
                        seed=seed,
                        drift=drift,
                        mode=m,
                        bytes=len(b),
                        ideal=err(z),
                        lossy=err(z * np.sqrt(trans)),
                        transmission=trans,
                        input_power_ratio=1 / trans,
                        serial_maps_per_slot=1 / n,
                        traversals=n,
                        compile_s=fit,
                        us=us,
                        fft8_per_map=n * 8,
                        maps=64,
                        updates=0,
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
                        [v[h] for h in ["bytes", "ideal", "lossy", "us"]]
                        for v in rows
                        if v["drift"] == k and v["mode"] == m
                    ],
                    0,
                )
                .round(5)
                .tolist()
                for k in [0, 0.05, 0.4]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
