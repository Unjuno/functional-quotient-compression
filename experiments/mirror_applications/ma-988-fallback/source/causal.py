import numpy as np, json, time, hashlib, sys, csv
from pathlib import Path

modes = ["local", "shared", "always", "local_gate", "grid", "mirror"]


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def gain(x, w):
    return abs((x.conj() * w).sum(-1)) ** 2


def pack(m, x):
    h = json.dumps([m, 16, 8, 0.65, 4, 64, 256]).encode().ljust(128)
    if m == "always":
        return h + bytes(64)
    w = np.linalg.svd(x, full_matrices=False)[2][:, 0]
    if m.startswith("local"):
        return h + w.astype("<c8").tobytes() + bytes(64 if m == "local_gate" else 0)
    u, s, v = np.linalg.svd(w, full_matrices=False)
    return (
        h
        + (u[:, :2] * s[:2]).astype("<c8").tobytes()
        + v[:2].astype("<c8").tobytes()
        + bytes(dict(shared=0, grid=16, mirror=64)[m])
    )


def decode(b):
    m = json.loads(b[:128])[0]
    if m == "always":
        return m, None
    if m.startswith("local"):
        w = np.frombuffer(b[128:1152], "<c8").reshape(16, 8)
    else:
        w = np.frombuffer(b[128:384], "<c8").reshape(16, 2) @ np.frombuffer(
            b[384:512], "<c8"
        ).reshape(2, 8)
    return m, unit(w[:, None])


def decide(m, w, x):
    shape = x.shape[:-1]
    if m in ("local", "shared"):
        return np.broadcast_to(w, x.shape), np.zeros(shape, bool), np.zeros(shape, int)
    flag = np.ones(shape, bool) if m == "always" else gain(x, w) < 0.65
    out = np.empty_like(x) if w is None else np.broadcast_to(w, x.shape).copy()
    if m == "grid":
        grid = np.exp(
            2j * np.pi * np.arange(64)[:, None] * np.arange(8) / 64
        ) / np.sqrt(8)
        j = abs(x[flag] @ grid.conj().T).argmax(1)
        out[flag] = grid[j]
    else:
        q = (np.rint(np.angle(x[flag]) * 8 / np.pi).astype(int) % 16).astype("u1")
        b = q[:, ::2] + 16 * q[:, 1::2]
        a = np.stack((b % 16, b // 16), -1).reshape(-1, 8)
        out[flag] = np.exp(1j * np.pi * a / 8) / np.sqrt(8)
    return out, flag, (m != "always") + flag.astype(int) * (6 if m == "grid" else 32)


def run(stage):
    rows = []
    for seed in [988] if stage == "development" else [98801, 98802, 98803]:
        rng = np.random.default_rng(seed)

        def noise(*s):
            return (rng.normal(size=s) + 1j * rng.normal(size=s)) / np.sqrt(2)

        a = unit(noise(16, 2) @ noise(2, 8))[:, None]
        train = unit(a + 0.05 * noise(16, 64, 8))
        regular = unit(a + 0.05 * noise(16, 1024, 8))
        rare = unit(noise(*regular.shape))
        u = rng.random(regular.shape[:-1])
        obs = 0.03 * noise(*regular.shape)
        innovation = unit(noise(*regular.shape))
        for prob in [0.1, 0.5]:
            x = np.where((u < prob)[:, :, None], rare, regular)
            current = unit(x + obs)
            for m in modes:
                start = time.perf_counter()
                b = pack(m, train)
                fit = time.perf_counter() - start
                args = decode(b)
                w, flag, bits = decide(*args, current)
                assert np.array_equal(
                    w, decide(*decode(bytes(bytearray(b))), current)[0]
                )
                start = time.perf_counter()
                for _ in range(5):
                    decide(*args, current)
                us = (time.perf_counter() - start) * 1e6 / 81920
                for rho in [0.95, 0.5]:
                    future = unit(rho * x + np.sqrt(1 - rho**2) * innovation)
                    rate = np.log2(1 + 10 * gain(future, w))
                    rows.append(
                        dict(
                            seed=seed,
                            prob=prob,
                            rho=rho,
                            mode=m,
                            bytes=len(b),
                            feedback=float(bits.mean()),
                            fallback=float(flag.mean()),
                            gross=float(rate.sum(0).mean()),
                            net=float((rate * (1 - bits / 256)).sum(0).mean()),
                            rare_rate=float(rate[u < prob].mean()),
                            train=1024,
                            test=16384,
                            updates=0,
                            compile_s=fit,
                            us=us,
                            gate_mac=8 if m in ("local_gate", "mirror", "grid") else 0,
                            grid_mac=512 if m == "grid" else 0,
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
                        [v[h] for h in ["bytes", "feedback", "fallback", "net", "us"]]
                        for v in rows
                        if v["mode"] == m and v["prob"] == p and v["rho"] == r
                    ],
                    0,
                )
                .round(5)
                .tolist()
                for p, r in [(0.1, 0.95), (0.1, 0.5), (0.5, 0.95)]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
