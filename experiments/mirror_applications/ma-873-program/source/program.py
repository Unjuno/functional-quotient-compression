import numpy as np
import time, csv, sys, json, hashlib
from pathlib import Path

MODES = "joint seen cart svd direct mirror".split()


def table(a, b):
    v = a[:, None, :] * b[None, :, 1, None]
    w = a[:, None, :] * b[None, :, 3, None]
    v[:, :, 0] += b[:, 0]
    w[:, :, 0] += b[:, 2]
    return np.concatenate([v, w], 2)


def design(x, y):
    return np.stack([np.ones_like(x), x, x * x, y, x * y, x * x * y], -1)


def world(seed):
    r = np.random.default_rng(seed)

    def learn(n, h):
        w = r.normal(size=(n, h.shape[1]))
        z = h @ w.T + r.normal(0, 0.05, (64, n))
        return w, np.linalg.lstsq(h, z, rcond=None)[0].T.astype("<f4")

    x, y = r.normal(size=(2, 64))
    h = design(x, y)
    a, u = learn(8, h[:, :3])
    b, v = learn(4, h[:, [0, 1, 3, 4]])
    i = np.arange(8).repeat(4)
    target = table(a, b)[i, i % 4]
    x, y = r.normal(size=(2, 32, 144))
    d = design(x, y)
    z = (d * target[:, None]).sum(-1)
    z[:, :16] += r.normal(0, 0.05, (32, 16))
    return u, v, d, z


def prepare(m, u, v):
    if m in ("mirror", "direct"):
        return None
    full = table(u, v).reshape(32, 6)
    seen = full[np.arange(32) % 4 != np.arange(32) // 4 % 4]

    if m == "svd":
        return np.linalg.svd(seen, full_matrices=False)[2][:4]
    return seen if m == "seen" else full


def infer(m, u, v, x, y, bank):
    def select(bank):
        return np.argmin(((x @ bank.T - y[:, None]) ** 2).sum(0))

    if m in ("joint", "cart", "seen"):
        b = bank
        return [u, v] if m == "joint" else [b], np.array([select(b)], "u1")
    if m == "mirror":
        j = 0
        for _ in range(2):
            i = select(table(u, v[j : j + 1])[:, 0])
            j = select(table(u[i : i + 1], v)[0])
        return [u, v], np.array([i, j], "u1")
    b = bank if m == "svd" else np.eye(6)
    z = x @ b.T
    c = np.linalg.solve(z.T @ z + 0.01 * np.eye(len(b)), z.T @ y)
    return [b] if m == "svd" else [], c.astype("<f4")


def pack(m, a, c):
    return (
        bytes([1, MODES.index(m)])
        + b"".join(v.astype("<f4").tobytes() for v in a)
        + np.stack(c).tobytes()
    )


def restore(p):
    m = MODES[p[1]]
    if m in ("mirror", "joint"):
        v = np.frombuffer(p, "<f4", 40, 2)
        ids = np.frombuffer(p, "u1", offset=162)
        i, j = ids.reshape(-1, 2).T if m == "mirror" else divmod(ids, 4)
        a = v[:24].reshape(8, 3)[i]
        b = v[24:].reshape(4, 4)[j]

        def f(x):
            h = (x[:, :, :3] * a[:, None]).sum(2)
            return b[:, 0:1] + b[:, 1:2] * h + x[:, :, 3] * (b[:, 2:3] + b[:, 3:4] * h)

        return f
    if m in ("seen", "cart"):
        n = 24 if m == "seen" else 32
        b = np.frombuffer(p, "<f4", n * 6, 2).reshape(n, 6)
        c = b[np.frombuffer(p, "u1", offset=2 + 24 * n)]
    else:
        a = np.frombuffer(p, "<f4", offset=2)
        c = (
            a.reshape(-1, 6)
            if m == "direct"
            else a[24:].reshape(-1, 4) @ a[:24].reshape(4, 6)
        )
    return lambda x: (x * c[:, None]).sum(2)


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [873] if dev else [87301, 87302, 87303]:
        start = time.perf_counter()
        u, v, d, z = world(seed)
        prep = time.perf_counter() - start
        for n in [1, 4, 16]:
            for m in MODES:
                start = time.perf_counter()
                bank = prepare(m, u, v)
                c = []
                for x, y in zip(d, z):
                    a, k = infer(m, u, v, x[:n], y[:n], bank)
                    c.append(k)
                adapt = time.perf_counter() - start
                p = pack(m, a, c)
                f = restore(p)
                q = d[:, 16:]
                pred = f(q)
                np.testing.assert_array_equal(pred, restore(bytes(bytearray(p)))(q))
                start = time.perf_counter()
                for _ in range(100):
                    f(q)
                us = (time.perf_counter() - start) * 1e6 / 409600
                rows.append(
                    dict(
                        seed=seed,
                        shots=n,
                        mode=m,
                        bytes=len(p),
                        state_B=k.nbytes,
                        candidates=dict(joint=32, cart=32, seen=24, mirror=24).get(
                            m, 0
                        ),
                        primitive_samples=768,
                        episodes=32,
                        query=4096,
                        updates=0,
                        setup_s=prep,
                        adapt_s=adapt,
                        us=us,
                        relative=np.linalg.norm(pred - z[:, 16:])
                        / np.linalg.norm(z[:, 16:]),
                        sha256=hashlib.sha256(p).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in MODES:
        print(
            m,
            *[
                np.mean(
                    [
                        [r[j] for j in ("bytes", "adapt_s", "us", "relative")]
                        for r in rows
                        if r["mode"] == m and r["shots"] == n
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for n in [1, 4, 16]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
