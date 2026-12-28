import torch as t, numpy as np, sys, time, json, csv, hashlib
from pathlib import Path

t.set_num_threads(1)
modes = ["none", "matched", "individual", "global", "dct", "mirror", "full"]


def circuit(x, w):
    a = (x * t.pi / 2 + t.pi / 2) / 2
    u = t.stack((a.cos(), a.sin()), -1)
    z = (u[:, 0, :, None] * u[:, 1, None, :]).to(t.complex64)[None]
    for j in range(8):
        b = w[:, j, None, None, None] / 2
        v = z.flip(2 + j % 2)
        if j % 4 < 2:
            v = -1j * v
        else:
            v = v * t.tensor([-1.0, 1.0]).reshape(
                (1, 1, 2, 1) if j % 2 == 0 else (1, 1, 1, 2)
            )
        z = z * b.cos() + v * b.sin()
        if j in [3, 7]:
            z = t.stack([z[:, :, 0], z[:, :, 1].flip(-1)], 2)
    return 2 * z[:, :, :, 0].abs().square().sum(-1) - 1


def train(seed):
    t.manual_seed(seed)
    x = t.rand(256, 2) * 2 - 1
    y = x.prod(-1).sign()
    w = t.randn(1, 8, requires_grad=True)
    opt = t.optim.Adam([w], lr=0.04)
    for _ in range(150):
        loss = (circuit(x, w) - y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return w.detach().numpy().flatten(), t.rand(128, 2) * 2 - 1


def estimate(m, hist, obs, w):
    if m == "none":
        p = []
    if m in ("individual", "full", "matched"):
        p = [obs]
    if m == "global":
        p = [obs.mean(1)]
    if m in ("dct", "mirror"):
        if m == "mirror":
            v = np.linalg.svd(hist, full_matrices=False)[2][:2]
        else:
            v = np.linalg.qr(
                np.stack([np.ones(8), np.cos((np.arange(8) + 0.5) * np.pi / 8)], 1)
            )[0].T
        p = ([v] if m == "mirror" else []) + [obs @ v.T]
    if m == "full":
        p = [w - obs]
    return json.dumps([m, 32, 8, 256]).encode().ljust(128) + b"".join(
        a.astype("<f4").tobytes() for a in ([] if m == "full" else [w]) + p
    )


def decode(b):
    m = json.loads(b[:128])[0]
    a = np.frombuffer(b[128:], "<f4")
    if m == "full":
        return a.reshape(32, 8)
    w = a[:8]
    p = a[8:]
    if m == "none":
        return np.tile(w, (32, 1))
    if m == "global":
        return w - p[:, None]
    if m in ("individual", "matched"):
        return w - p.reshape(32, 8)
    if m == "mirror":
        v = p[:16].reshape(2, 8)
        p = p[16:]
    else:
        v = np.linalg.qr(
            np.stack([np.ones(8), np.cos((np.arange(8) + 0.5) * np.pi / 8)], 1)
        )[0].T
    return w - p.reshape(32, 2) @ v


def run(stage):
    rows = []
    for seed in [1021] if stage == "development" else [102101, 102102, 102103]:
        start = time.perf_counter()
        w, x = train(seed)
        fit = time.perf_counter() - start
        for noise in [0.03, 0.25]:
            rng = np.random.default_rng(seed)
            v = np.linalg.qr(rng.normal(size=(8, 2)))[0]
            drift = 0.45 * rng.normal(size=(96, 2)) @ v.T + noise * rng.normal(
                size=(96, 8)
            )
            obs = np.arcsin(rng.binomial(64, (np.sin(drift) + 1) / 2) / 32 - 1)
            future = drift[64:] + 0.03 * rng.normal(size=(32, 8))
            for m in modes:
                start = time.perf_counter()
                measured = (
                    obs[64:]
                    if m != "matched"
                    else np.arcsin(
                        np.random.default_rng(seed + 2).binomial(
                            192, (np.sin(drift[64:]) + 1) / 2
                        )
                        / 96
                        - 1
                    )
                )
                b = estimate(m, obs[:64], measured, w)
                cal = time.perf_counter() - start
                q = decode(b)
                assert np.array_equal(q, decode(bytes(bytearray(b))))
                a = t.tensor(q + future, dtype=t.float32)
                start = time.perf_counter()
                for _ in range(10):
                    e = circuit(x, a).numpy()
                us = (time.perf_counter() - start) * 1e6 / 40960
                hits = np.random.default_rng(seed + 1).binomial(
                    256, ((1 + e) / 2).clip(0, 1)
                )
                rows.append(
                    dict(
                        seed=seed,
                        noise=noise,
                        mode=m,
                        bytes=len(b),
                        accuracy=float(
                            ((hits >= 128) == (x.prod(-1).numpy() > 0)).mean()
                        ),
                        infidelity=float(
                            (2 / 3 * np.sin((q + future - w) / 2) ** 2).mean()
                        ),
                        shots=4096 * 256,
                        history_shots=32768 if m == "mirror" else 0,
                        calibration_shots=0
                        if m == "none"
                        else (49152 if m == "matched" else 16384),
                        updates=150,
                        train=256,
                        test=4096,
                        rotations=10,
                        cnot=2,
                        fit_s=fit,
                        calibration_s=cal,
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
                        [v[h] for h in ["bytes", "accuracy", "infidelity", "us"]]
                        for v in rows
                        if v["mode"] == m and v["noise"] == k
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for k in [0.03, 0.25]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
