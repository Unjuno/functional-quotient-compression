import torch as t
import numpy as np
from sklearn.datasets import load_digits
import sys, json, hashlib, time, csv
from pathlib import Path

t.set_num_threads(1)
MODES = "none bank gains vera sigmoid shear mirror".split()


def conditions(x):
    a = x.reshape(-1, 8, 8)
    return t.stack(
        [
            a - a.roll(1, 1),
            a - a.roll(1, 2),
            a.reshape(-1, 4, 2, 4, 2)
            .mean((2, 4))
            .repeat_interleave(2, 1)
            .repeat_interleave(2, 2),
            a * (t.arange(8) % 2)[:, None],
        ]
    ).flatten(2)


def init(m):
    if m == "none":
        return []
    if m == "bank":
        return [t.randn(4, 64, 8) * 0.1, t.randn(4, 8, 64) * 0.1]
    p = [t.randn(64, 8) * 0.1, t.randn(8, 64) * 0.1]
    if m == "vera":
        return p + [t.ones(4, 8), t.ones(4, 64)]
    return p + [t.ones(4, 8 if m == "gains" else 4) * 0.5]


def inject(m, p, c, h):
    a, b, *rest = p
    z = c @ a
    if m == "bank":
        return z @ b
    g = rest[0][:, None]
    if m == "vera":
        return (z * g) @ b * rest[1][:, None]
    if m == "gains":
        return (z * g) @ b
    u, v = z.chunk(2, -1)
    d = g * h[None, :, :4]
    if m == "sigmoid":
        u, v = u * d.sigmoid() * 2, v * (-d).sigmoid() * 2
    if m == "shear":
        u, v = u - d * v, v + d * u
    if m == "mirror":
        u, v = u * d.cos() - v * d.sin(), v * d.cos() + u * d.sin()
    return t.cat([u, v], -1) @ b


def predict(m, w, p, x, c):
    a, b, d, e = w
    h = x @ a + b
    if m == "none":
        return (h.relu() @ d + e).expand(4, -1, -1)
    return (h + inject(m, p, c, h)).relu() @ d + e


def train(seed, x, w=None, m="none"):
    t.manual_seed(seed)
    base = w is None
    if base:
        w = [t.randn(64, 64) * 0.1, t.zeros(64), t.randn(64, 64) * 0.1, t.zeros(64)]
    p = init(m)
    if not base and m == "none":
        return p
    opt = t.optim.Adam(
        [a.requires_grad_() for a in (w if base else p[2:] if m == "vera" else p)],
        lr=0.005,
    )
    t.manual_seed(seed + 123)
    for _ in range(400):
        y = x[t.randint(len(x), (64,))]
        z = predict(m, w, p, y + 0.6 * t.randn_like(y), conditions(y))
        opt.zero_grad()
        (z - y).square().mean().backward()
        opt.step()
    return [a.detach() for a in (w if base else p)]


def pack(m, w, p):
    header = json.dumps([m, [list(v.shape) for v in w + p]]).encode()
    return header.ljust(160) + b"".join(
        a.numpy().astype("<f4").tobytes() for a in w + p
    )


def restore(b):
    m, shapes = json.loads(b[:160])
    a = np.frombuffer(b, "<f4", offset=160)
    p = []
    for s in shapes:
        n = np.prod(s)
        p.append(t.from_numpy(a[:n].copy()).reshape(s))
        a = a[n:]
    assert not len(a)
    return m, p[:4], p[4:]


def main(stage):
    dev = stage == "development"
    rows = []
    x = t.tensor(load_digits().data, dtype=t.float32) / 16
    y = x[1200:1400] if dev else x[1400:]
    c = conditions(y)
    for seed in [756] if dev else [75601, 75602, 75603]:
        start = time.perf_counter()
        w = train(seed, x[:1200])
        base_s = time.perf_counter() - start
        t.manual_seed(seed + 42)
        q = y + 0.6 * t.randn_like(y)
        for m in MODES:
            start = time.perf_counter()
            p = train(seed + 1, x[:1200], w, m)
            adapt = time.perf_counter() - start
            b = pack(m, w, p)
            args = restore(b)
            z = predict(*args, q, c)
            t.testing.assert_close(z, predict(m, w, p, q, c), atol=0, rtol=0)
            start = time.perf_counter()
            for _ in range(30):
                predict(*args, q, c)
            us = (time.perf_counter() - start) * 1e6 / (30 * len(y) * 4)
            errs = (z - y).square().mean((1, 2))
            if m == "bank":
                bank = errs
            ctl = t.stack([conditions(z[i])[i] for i in range(4)])
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=len(b),
                    adapter_B=len(b) - len(pack("none", w, [])),
                    steps=400 + 400 * (m != "none"),
                    train=1200,
                    test=len(y),
                    base_s=base_s,
                    fit_s=adapt,
                    us=us,
                    mac_batch_per_image=4096 + (4096 + 1024) * 4
                    if m != "none"
                    else 8192,
                    mse=float(errs.mean()),
                    condition=float((ctl - c).square().mean()),
                    worst=float((errs - bank).max()) if m != "none" else None,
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
                        r[k] or 0
                        for k in (
                            "bytes",
                            "adapter_B",
                            "us",
                            "mse",
                            "condition",
                            "worst",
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
