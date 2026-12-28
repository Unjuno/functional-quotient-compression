import numpy as np, json, sys, csv, time, hashlib
from pathlib import Path
from mesh import mesh, tau

modes = ["direct", "affine", "mirror"]


def pack(m, k, p, bias):
    h = (
        json.dumps([m, k, 32, 64, 12, 8]).encode().ljust(128)
        + bias.astype("<f4").tobytes()
    )
    if m == "direct":
        j = np.rint(p / tau * 2**k).astype(int) % 2**k
    else:
        a = np.angle(np.exp(1j * p).mean(0))
        d = np.angle(np.exp(1j * (p - a)))
        r = np.maximum(abs(d).max(0 if m == "affine" else None), 1e-8)
        h += a.astype("<f4").tobytes() + np.asarray(r, dtype="<f4").tobytes()
        j = np.rint((d / r + 1) / 2 * (2**k - 1)).astype(int)
    return h + np.packbits((j[:, :, None] >> np.arange(k)) & 1).tobytes()


def decode(b):
    m, k, *_ = json.loads(b[:128])

    def f(i, n):
        return np.frombuffer(b, "<f4", n, i).astype(float)

    bias = f(128, 64)
    j = np.unpackbits(np.frombuffer(b[-256 * k :], "u1")).reshape(32, 64, k) @ (
        1 << np.arange(k)
    )
    if m == "direct":
        p = j * tau / 2**k
    else:
        p = f(384, 64) + (j * 2 / (2**k - 1) - 1) * f(640, 64 if m == "affine" else 1)
    return np.rint((p - bias) * 4096 / tau) % 4096 * tau / 4096


def run(stage):
    rows = []
    for seed in [978] if stage == "development" else [97801, 97802, 97803]:
        rng = np.random.default_rng(seed)
        bias = rng.normal(0, 0.04, 64)
        a = rng.uniform(0, tau, 64)
        d = rng.uniform(-1, 1, (32, 64))
        for width in [0.2, np.pi]:
            p = (a + width * d) % tau
            ref = mesh(p)
            for m in modes:
                for k in range(2, 13):
                    start = time.perf_counter()
                    b = pack(m, k, p, bias)
                    fit = time.perf_counter() - start
                    q = decode(b) + bias
                    assert np.array_equal(q, decode(bytes(bytearray(b))) + bias)
                    z = mesh(q)
                    h = mesh(q, 0.1)
                    start = time.perf_counter()
                    for _ in range(4):
                        mesh(decode(b) + bias)
                    us = (time.perf_counter() - start) * 1e6 / 128

                    def err(x):
                        return float(np.linalg.norm(x - ref) / np.linalg.norm(ref))

                    rows.append(
                        dict(
                            seed=seed,
                            width=width,
                            mode=m,
                            bits=k,
                            bytes=len(b),
                            code_bits=k * 2048,
                            error=err(z),
                            stress=err(h),
                            loss_db=float(
                                -20 * np.log10(np.linalg.norm(h) / np.linalg.norm(z))
                            ),
                            compile_s=fit,
                            us=us,
                            maps=32,
                            mzi=28,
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
    for w in [0.2, np.pi]:
        for m in modes:
            for k in range(2, 13):
                v = np.mean(
                    [
                        [r[h] for h in ["bytes", "error", "stress", "loss_db", "us"]]
                        for r in rows
                        if r["mode"] == m and r["bits"] == k and r["width"] == w
                    ],
                    0,
                )
                if v[1] <= 0.03:
                    print(w, m, k, v.round(6))
                    break


if __name__ == "__main__":
    run(sys.argv[1])
