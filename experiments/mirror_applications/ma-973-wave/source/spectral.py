import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from mesh import mesh, tau

z = np.linspace(-1, 1, 8)
modes = ["full", "byte", "task", "linear", "mirror", "rank1"]


def pack(m, p):
    a = p.mean(1)
    b = (p * z[None, :, None]).sum(1) / (z @ z)
    c = b.mean(0, keepdims=True)
    bits = 8 if m == "byte" else 12
    h = json.dumps([m, bits, 16, 8, 64, 1550, 20, 0.08, 0.02, 0.03]).encode().ljust(128)

    def q(x):
        return (
            np.rint(np.clip(x, 0, tau) / tau * (2**bits - 1))
            .astype("u1" if bits == 8 else "<u2")
            .tobytes()
        )

    if m in ["full", "byte"]:
        return h + q(p)
    h += q(a)
    if m == "task":
        return h
    if m == "linear":
        return h + q(b + np.pi)
    h += q(c + np.pi)
    if m == "mirror":
        return h
    u, s, v = np.linalg.svd(b - c, full_matrices=False)
    return h + q(u[:, 0] * s[0] + np.pi) + q(v[0] + np.pi)


def decode(b):
    m, k, *_ = json.loads(b[:128])
    p = np.frombuffer(b[128:], "u1" if k == 8 else "<u2") * tau / (2**k - 1)
    if m in ["full", "byte"]:
        return p.reshape(16, 8, 64)
    a = p[:1024].reshape(16, 1, 64)
    if m == "task":
        return np.repeat(a, 8, 1)
    v = p[1024:] - np.pi
    w = v.reshape(16, 64) if m == "linear" else v[:64][None]
    if m == "rank1":
        w = w + np.outer(v[64:80], v[80:])
    return a + z[None, :, None] * w[:, None]


def optical(p, d=False, l=False):
    if d:
        p = p * 1550 / (1550 + 20 * z[None, :, None])
    db = np.tile(0.08 + 0.02 * z, 16)[:, None] if l else 0
    return mesh(p.reshape(-1, 64), db).reshape(16, 8, 8, 8)


def mix(a):
    y = a.copy()
    y[:, 1:] += 0.03 * a[:, :-1]
    y[:, :-1] += 0.03 * a[:, 1:]
    return y


def run(stage):
    rows = []
    for seed in [973] if stage == "development" else [97301, 97302, 97303]:
        rng = np.random.default_rng(seed)
        a = rng.uniform(1, 5, (16, 1, 64))
        c = rng.normal(size=(1, 1, 64)) * 0.15
        v = rng.normal(size=a.shape)
        for drift in [0, 0.05, 0.25]:
            p = a + z[None, :, None] * (c + v * drift)
            ref = optical(p)

            def err(x):
                return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))

            for m in modes:
                start = time.perf_counter()
                b = pack(m, p)
                fit = time.perf_counter() - start
                q = decode(b)
                assert np.array_equal(q, decode(bytes(bytearray(b))))
                h = optical(q, True, True)
                out = mix(h)
                start = time.perf_counter()
                for _ in range(8):
                    mix(optical(decode(b), True, True))
                us = (time.perf_counter() - start) * 1e6 / 1024
                rows.append(
                    dict(
                        seed=seed,
                        drift=drift,
                        mode=m,
                        bytes=len(b),
                        config_bits=len(b) * 8,
                        compile_s=fit,
                        cpu_us=us,
                        mzi_per_map=28,
                        maps=128,
                        updates=0,
                        nominal=err(optical(q)),
                        dispersion_only=err(optical(q, True)),
                        loss_only=err(optical(q, False, True)),
                        mixed_only=err(mix(optical(q))),
                        stress=err(out),
                        xtalk_db=float(
                            20 * np.log10(np.linalg.norm(out - h) / np.linalg.norm(h))
                        ),
                        loss_db=json.dumps(
                            (
                                -10 * np.log10(np.mean(abs(h) ** 2, axis=(0, 2, 3)) * 8)
                            ).tolist()
                        ),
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
                        [v[h] for h in ["bytes", "nominal", "stress", "cpu_us"]]
                        for v in rows
                        if v["drift"] == k and v["mode"] == m
                    ],
                    0,
                )
                .round(5)
                .tolist()
                for k in [0, 0.05, 0.25]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
