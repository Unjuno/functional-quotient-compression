import torch as t
import numpy as np
from pathlib import Path
import sys, json, csv, time, hashlib, itertools

t.set_num_threads(1)
MODES = "static tanh sigmoid input readout mirror".split()


def codes():
    rows = []
    for i, j in [(0, 1), (1, 2), (2, 3), (3, 0), (0, 2), (1, 3)]:
        for a, b in itertools.product([-1, 1], repeat=2):
            c = t.zeros(4)
            c[i] = a
            c[j] = b
            rows.append(c)
    return t.stack(rows)


def atom(m, h, u, v, c):
    z = (h @ u).reshape(len(h), 4, -1)
    if m == "tanh":
        z = z.tanh()
    elif m == "sigmoid":
        z = z * z[:, :, :1].sigmoid()
    elif m != "static":
        a, b = z.unbind(-1)
        l = a.cos()
        s = a.sin()
        z = t.stack([l * a - s * b, s * a + l * b], -1)
    return (z * c[:, :, None]).flatten(1) @ v


def rollout(m, p, x, c, delta=0):
    w, u, v = p
    h = t.zeros_like(x[0])
    h[:, 0] = delta
    out = []
    for a in x:
        b = h @ w + a
        if m == "readout":
            h = b.tanh()
            out.append(h + atom(m, h, u, v, c))
        else:
            h = (b + atom(m, a if m == "input" else h, u, v, c)).tanh()
            out.append(h)
    return t.stack(out)


def world(seed):
    t.manual_seed(seed)

    def q():
        return t.linalg.qr(t.randn(16, 16))[0]

    w = 0.65 * q()
    p = [
        w,
        t.cat([q()[:, :3] for _ in range(4)], 1),
        0.3 * t.cat([q()[:3] for _ in range(4)]),
    ]

    def sample(c, n, l):
        c = c.repeat_interleave(n, 0)
        x = t.randn(l, len(c), 16) * 0.4
        return x, c, rollout("tanh", p, x, c)

    return w, sample(codes()[:16], 16, 12), sample(codes()[16:], 32, 64)


def fit(seed, m, w, data):
    t.manual_seed(seed + 1000)
    x, c, y = data
    u = (t.randn(16, 8) * 0.1).requires_grad_()
    v = (t.randn(8, 16) * 0.1).requires_grad_()
    opt = t.optim.Adam([u, v], lr=0.02)
    for _ in range(250):
        j = t.randint(len(c), (64,))
        opt.zero_grad()
        loss = (rollout(m, [w, u, v], x[:, j], c[j]) - y[:, j]).square().mean()
        loss.backward()
        opt.step()
    return w, u.detach(), v.detach()


def pack(m, p):
    return (
        bytes([1, MODES.index(m)])
        + b"".join(v.numpy().astype("<f4").tobytes() for v in p)
        + codes().numpy().astype("i1").tobytes()
    )


def restore(b):
    a = t.from_numpy(np.frombuffer(b, "<f4", 512, 2).copy())
    return (
        MODES[b[1]],
        (a[:256].reshape(16, 16), a[256:384].reshape(16, 8), a[384:].reshape(8, 16)),
        t.tensor(np.frombuffer(b[-96:], "i1").reshape(24, 4).copy()).float(),
    )


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [798] if dev else [79801, 79802, 79803]:
        w, tr, (x, c, y) = world(seed)
        for m in MODES:
            start = time.perf_counter()
            p = fit(seed, m, w, tr)
            fit_s = time.perf_counter() - start
            b = pack(m, p)
            name, state, table = restore(b)
            q = table[16:].repeat_interleave(32, 0)
            z = rollout(name, state, x, q)
            t.testing.assert_close(z, rollout(m, p, x, c), rtol=0, atol=0)
            start = time.perf_counter()
            for _ in range(10):
                rollout(name, state, x, q)
            us = (time.perf_counter() - start) * 1e6 / (10 * 64 * 256)
            err = lambda a: float(t.linalg.norm(a - y) / t.linalg.norm(y))
            amp = (rollout(name, state, x, q, 1e-4) - z).norm(dim=-1) / 1e-4
            drop = q.clone()
            drop[t.arange(len(q)), q.abs().argmax(1)] = 0
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=len(b),
                    rank=2,
                    train=256,
                    test=256,
                    updates=250,
                    mac_step=512,
                    fit_s=fit_s,
                    us_step=us,
                    error=err(z),
                    zero=err(rollout(m, p, x, q * 0)),
                    drop=err(rollout(m, p, x, drop)),
                    final_amp=float(amp[-1].max()),
                    peak_amp=float(amp.max()),
                    sha256=hashlib.sha256(b).hexdigest(),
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
            np.mean(
                [
                    [
                        r[k]
                        for k in (
                            "error",
                            "zero",
                            "drop",
                            "final_amp",
                            "peak_amp",
                            "us_step",
                        )
                    ]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            )
            .round(6)
            .tolist(),
        )


if __name__ == "__main__":
    main(sys.argv[1])
