import numpy as np, sys, json, time, hashlib, csv
from pathlib import Path

tau = 2 * np.pi
i = np.arange(8)
F = np.fft.fft(np.eye(8), norm="ortho")
modes = ["flat", "fixed", "grid", "phase", "steer", "mirror"]


def bank(p):
    return np.exp(1j * p[:, :, None]) * F


def pack(m, p):
    h = json.dumps([m, 32, 8, 64, 16, 48, -60, 12]).encode().ljust(128)
    if m == "flat":
        return h + bank(p).astype("<c8").tobytes()
    if m == "fixed":
        return h
    if m == "phase":
        return h + (np.rint(p / tau * 256) % 256).astype("u1").tobytes()
    a = (
        (p * i).sum(1) / (i @ i)
        if m == "mirror"
        else np.linalg.lstsq(i[:, None], p.T, rcond=None)[0][0]
    )
    n = 8 if m == "grid" else 4096
    return h + (np.rint(a / tau * n) % n).astype("u1" if n == 8 else "<u2").tobytes()


def decode(b):
    m = json.loads(b[:128])[0]
    if m == "flat":
        return np.frombuffer(b[128:], "<c8").reshape(32, 8, 8)
    if m == "fixed":
        return np.broadcast_to(F, (32, 8, 8))
    if m == "phase":
        return bank(np.frombuffer(b[128:], "u1").reshape(32, 8) * tau / 256)
    n = 8 if m == "grid" else 4096
    return bank(
        np.frombuffer(b[128:], "u1" if n == 8 else "<u2")[:, None] * i * tau / n
    )


def mask(z):
    s = np.zeros((32, 16, 64, 8), complex)
    s[:, :, 16:48] = z.reshape(32, 16, 32, 8)
    y = np.fft.fft(np.fft.ifft(s, axis=2), axis=2)
    return 10 * np.log10(
        max(
            1e-32,
            np.linalg.norm(y[:, :, [*range(16), *range(48, 64)]]) ** 2
            / np.linalg.norm(z) ** 2,
        )
    )


def main(stage):
    rows = []
    for seed in [987] if stage == "development" else [98701, 98702, 98703]:
        rng = np.random.default_rng(seed)
        a = rng.uniform(-np.pi, np.pi, (32, 1)) * i
        d = rng.normal(size=a.shape)
        x = np.exp(0.25j * np.pi * (1 + 2 * rng.integers(4, size=(32, 512, 8))))
        for jitter in [0, 0.1, 0.5]:
            p = a + jitter * d
            h = bank(p).conj().transpose(0, 2, 1)
            for m in modes:
                start = time.perf_counter()
                b = pack(m, p)
                fit = time.perf_counter() - start
                w = decode(b)
                assert np.array_equal(w, decode(bytes(bytearray(b))))
                z = w @ x.transpose(0, 2, 1)
                y = (h @ z).transpose(0, 2, 1)
                start = time.perf_counter()
                for _ in range(12):
                    decode(b) @ x.transpose(0, 2, 1)
                us = (time.perf_counter() - start) * 1e6 / (12 * 16384)
                rows.append(
                    dict(
                        seed=seed,
                        jitter=jitter,
                        mode=m,
                        bytes=len(b),
                        feedback_bits=0 if m == "fixed" else 5,
                        evm=float(np.linalg.norm(y - x) / np.linalg.norm(x)),
                        gain=float(
                            (abs(np.diagonal(h @ w, axis1=1, axis2=2)) ** 2).mean()
                        ),
                        mask_db=float(mask(z.transpose(0, 2, 1))),
                        alias=bool(np.array_equal(w, decode(pack("steer", p)))),
                        phase_sites=0 if m in ["fixed", "flat"] else 8,
                        complex_mac=64,
                        examples=16384,
                        updates=0,
                        compile_s=fit,
                        us=us,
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
                        [v[h] for h in ["bytes", "evm", "gain", "us", "alias"]]
                        for v in rows
                        if v["jitter"] == k and v["mode"] == m
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for k in [0, 0.1, 0.5]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
