import numpy as np
from pathlib import Path
import sys, csv, time, hashlib, json

MODES = "static full cached zero rank2 sparse mirror".split()


def world(seed, r):
    g = np.random.default_rng(seed)
    a, b = np.linalg.qr(g.normal(size=(2, 16, 16)))[0]
    u, v = np.linalg.qr(g.normal(size=(2, 16, 16, 16)))[0]
    d = 0.08 * u[:, :, :r] @ v[:, :, :r].transpose(0, 2, 1)
    theta = g.uniform(-0.6, 0.6, 16)
    bank = 0.85 * np.stack([a @ b, b @ a])
    train = bank[(np.linspace(-1, 1, 32)[:, None] > theta).astype(int)] + d
    x = g.uniform(-1, 1, (64, 16))
    noise = g.normal(size=(64, 16, 16))
    return a, b, train, x, noise, bank[(x > theta).astype(int)] + d


def fit(m, a, b, y):
    j = np.linalg.norm(np.diff(y, axis=0), axis=(2, 3)).argmax(0)
    t = (j + 0.5) * 2 / 31 - 1
    h = bytes([1, MODES.index(m)])

    def fp(*args):
        return b"".join(v.astype("<f4").tobytes() for v in args)

    bank = 0.85 * np.stack([a @ b, b @ a])
    if m == "full":
        return h + fp(t, y[0], y[-1])
    if m == "static":
        base = bank.mean(0)
        h += fp(base)
        d = y.mean(0) - base
    else:
        h += fp(t)
        h += fp(bank) if m == "cached" else fp(a, b)
        d = y[0] - bank[0]
    if m == "zero":
        return h
    if m == "sparse":
        z = d.reshape(16, 256)
        i = np.argsort(-abs(z), axis=1)[:, :25].astype("u1")
        return h + i.tobytes() + fp(np.take_along_axis(z, i, 1))
    u, s, v = np.linalg.svd(d)
    k = 2 if m == "rank2" else 1
    return h + fp(u[:, :, :k] * s[:, None, :k], v[:, :k])


def restore(p):
    m = MODES[p[1]]
    a = np.frombuffer(p, "<f4", offset=2)

    def take(*shape):
        nonlocal a
        n = np.prod(shape)
        z = a[:n].reshape(shape)
        a = a[n:]
        return z

    if m == "static":
        base = take(16, 16)
    else:
        t = take(16)
        if m == "full":
            bank = take(2, 16, 16, 16)
        elif m == "cached":
            bank = take(2, 16, 16)
        else:
            l, r = take(2, 16, 16)
    if m == "sparse":
        i = take(100).view("u1").reshape(16, 25)
        val = take(16, 25)
    elif m not in ("zero", "full"):
        k = 2 if m == "rank2" else 1
        u, v = take(16, 16, k), take(16, k, 16)
    assert not len(a)

    def step(x, z):
        if m == "static":
            y = z @ base.T
        else:
            sel = x > t
            if m in ("cached", "full"):
                mat = (
                    bank[sel.astype(int)]
                    if m == "cached"
                    else bank[sel.astype(int), np.arange(16)]
                )
                y = (mat @ z[:, :, None])[:, :, 0]
            else:
                y = np.empty_like(z)
                for mask, f, g in [(sel, l, r), (~sel, r, l)]:
                    y[mask] = 0.85 * ((z[mask] @ f.T) @ g.T)
        if m == "sparse":
            np.add.at(
                y,
                (np.arange(16)[:, None], i // 16),
                val * np.take_along_axis(z, i % 16, 1),
            )
        elif m not in ("zero", "full"):
            y += (u @ (v @ z[:, :, None]))[:, :, 0]
        return y

    return step


def rollout(f, x, noise):
    z = np.zeros((16, 16))
    out = []
    for a, b in zip(x, noise):
        z = f(a, z) + b
        out.append(z)
    return np.stack(out)


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [664] if dev else [66401, 66402, 66403]:
        for rank in [0, 1, 4, 16]:
            a, b, y, x, n, actual = world(seed, rank)
            truth = rollout(lambda mat, z: (mat @ z[:, :, None])[:, :, 0], actual, n)
            for m in MODES:
                start = time.perf_counter()
                p = fit(m, a, b, y)
                fit_s = time.perf_counter() - start
                f = restore(p)
                z = rollout(f, x, n)
                np.testing.assert_array_equal(
                    z, rollout(restore(bytes(bytearray(p))), x, n)
                )
                start = time.perf_counter()
                for _ in range(4):
                    rollout(f, x, n)
                us = (time.perf_counter() - start) * 1e6 / 4096
                rows.append(
                    dict(
                        seed=seed,
                        rank=rank,
                        mode=m,
                        bytes=len(p),
                        live_B=16 * 16 * 8,
                        train=512,
                        test=1024,
                        updates=0,
                        mac_step=dict(
                            static=288,
                            full=256,
                            cached=288,
                            zero=512,
                            rank2=576,
                            sparse=537,
                            mirror=544,
                        )[m],
                        fit_s=fit_s,
                        us=us,
                        nmse=np.sum((truth - z) ** 2) / np.sum(truth**2),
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
            next(r["bytes"] for r in rows if r["mode"] == m),
            *[
                np.mean(
                    [
                        [r["nmse"], r["us"]]
                        for r in rows
                        if r["mode"] == m and r["rank"] == k
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for k in [0, 1, 4, 16]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
