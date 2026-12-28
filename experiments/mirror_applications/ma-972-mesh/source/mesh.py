import numpy as np, json, sys, time, csv, hashlib
from pathlib import Path

tau = 2 * np.pi
modes = ["full", "shared", "mirror", "local", "four"]


def mesh(p, db=0):
    a = np.tile(np.eye(8, dtype=complex), (len(p), 1, 1))
    j = 0
    for layer in range(8):
        for i in range(layer % 2, 7, 2):
            th = p[:, j, None] / 2
            ph = np.exp(1j * p[:, j + 1, None])
            j += 2
            u = a[:, i] * ph
            v = a[:, i + 1].copy()
            scale = 10 ** (-db / 20) * np.exp(1j * th)
            a[:, i] = (np.cos(th) * u - np.sin(th) * v) * scale
            a[:, i + 1] = (np.sin(th) * u + np.cos(th) * v) * scale
    assert j == 56
    return a * np.exp(1j * p[:, 56:, None])


def pack(m, p):
    h = json.dumps([m, 8, 8, 32, 64, 8, 4 if m == "four" else 12]).encode().ljust(96)
    if m == "four":
        q = np.rint(p / tau * 16).astype(int) % 16
        return h + (q[:, ::2] + 16 * q[:, 1::2]).astype("u1").tobytes()

    def quant(x):
        return (np.rint(x / tau * 4096).astype(int) % 4096).astype("<u2").tobytes()

    if m == "full":
        return h + quant(p)
    a = np.angle(np.exp(1j * p).mean(0)) % tau
    h += quant(a)
    if m == "shared":
        return h
    e = np.angle(np.exp(1j * (p - a))) ** 2
    j = np.argsort(e if m == "local" else e.mean(0, keepdims=True), axis=1)[:, -8:]
    return h + j.astype("u1").tobytes() + quant(np.take_along_axis(p, j, 1))


def decode(b):
    m = json.loads(b[:96])[0]
    if m == "four":
        q = np.frombuffer(b[96:], "u1")
        return np.stack([q % 16, q // 16], 1).reshape(32, 64) * tau / 16
    if m == "full":
        return np.frombuffer(b[96:], "<u2").reshape(32, 64) * tau / 4096
    a = np.tile(np.frombuffer(b[96:224], "<u2"), (32, 1))
    if m != "shared":
        n = 8 if m == "mirror" else 256
        j = np.frombuffer(b[224 : 224 + n], "u1").reshape(-1, 8)
        a[np.arange(32)[:, None], j] = np.frombuffer(b[224 + n :], "<u2").reshape(32, 8)
    return a * tau / 4096


def run(stage):
    rows = []
    for seed in [972] if stage == "development" else [97201, 97202, 97203]:
        rng = np.random.default_rng(seed)
        for kind in ["common", "moving", "independent"]:
            p = rng.random((32, 64)) * tau
            if kind != "independent":
                j = rng.random((1 if kind == "common" else 32, 64)).argsort(1)[:, :8]
                mask = np.zeros_like(p, bool)
                mask[np.arange(32)[:, None], j] = True
                p = np.where(mask, p, rng.random((1, 64)) * tau)
            target = mesh(p)
            noise = rng.normal(0, 0.01, p.shape)
            for m in modes:
                start = time.perf_counter()
                b = pack(m, p)
                compile_s = time.perf_counter() - start
                q = decode(b)
                assert np.array_equal(q, decode(bytes(bytearray(b))))
                start = time.perf_counter()
                for _ in range(20):
                    z = mesh(decode(b))
                us = (time.perf_counter() - start) * 1e6 / 640
                stressed = mesh(q + noise, 0.1)

                def err(x):
                    return float(np.linalg.norm(x - target) / np.linalg.norm(target))

                changes = float((np.diff(q, axis=0) != 0).sum(1).mean())
                rows.append(
                    dict(
                        seed=seed,
                        kind=kind,
                        mode=m,
                        bytes=len(b),
                        error=err(z),
                        stress_error=err(stressed),
                        sim_loss_db=float(
                            -10 * np.log10(np.mean(abs(stressed) ** 2) * 8)
                        ),
                        changed=changes,
                        changed_bits=changes * (4 if m == "four" else 12),
                        compile_s=compile_s,
                        cpu_us=us,
                        tasks=32,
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
                                "stress_error",
                                "changed",
                                "cpu_us",
                            ]
                        ]
                        for v in rows
                        if v["kind"] == k and v["mode"] == m
                    ],
                    0,
                )
                .round(5)
                .tolist()
                for k in ["common", "moving", "independent"]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
