import sys, time, csv, hashlib, json
import torch as t
import numpy as np
from pathlib import Path

t.set_num_threads(1)
MODES = "embedding gain rank2 private basis mirror".split()


def world(seed):
    t.manual_seed(seed)
    k = 0.5 + t.rand(4)
    rest = 0.5 + 1.5 * t.rand(4)
    freq = 1 + 2 * t.rand(4)
    a, b = t.cartesian_prod(t.arange(4), t.arange(4)).T

    def sample(mask, n, s):
        i, j = a[mask], b[mask]
        x = t.randn(len(i), n, 3) * s
        r = x.norm(dim=-1)
        y = (
            x
            * (k[i, None] * (r - rest[j, None]) + 0.1 * (r * freq[i, None]).sin())[
                :, :, None
            ]
        )
        return i, j, x, y

    return sample(a != b, 128, 1), sample(a == b, 256, 1), sample(a == b, 256, 1.5)


def init(m):
    p = [t.randn(1, 16) * 0.2, t.randn(16) * 0.2, t.randn(16, 1) * 0.2]
    if m == "private":
        return p[:2] + [t.randn(16, 16, 1) * 0.2]
    if m == "basis":
        return p[:2] + [t.randn(16, 4) * 0.2, t.randn(8, 4) * 0.2]
    p.append(t.randn(8, 8) * 0.2)
    if m == "embedding":
        p.append(t.randn(16, 16) * 0.2)
    if m == "rank2":
        p.extend([t.randn(16, 2) * 0.2, t.randn(2, 16) * 0.2])
    return p


def predict(m, p, i, j, x):
    a, b, w, *extra = p
    h = x.norm(dim=-1, keepdim=True) @ a + b
    if m == "private":
        return x * (h.tanh() @ w[4 * i + j])
    e = extra[0]
    g = e[i] + e[4 + j]
    if m == "basis":
        return x * ((h.tanh() @ w) * g[:, None]).sum(-1, keepdim=True)
    if m == "embedding":
        h = h + (t.cat([e[i], e[4 + j]], 1) @ extra[1])[:, None]
    elif m == "gain":
        h = h * (1 + g[:, None].repeat(1, 1, 2))
    elif m == "rank2":
        h = h + ((h @ extra[1]) * g.reshape(-1, 2, 4).mean(-1)[:, None]) @ extra[2]
    else:
        u, v = h.chunk(2, -1)
        c = g.cos()[:, None]
        s = g.sin()[:, None]
        h = t.cat([u * c - v * s, v * c + u * s], -1)
    return x * (h.tanh() @ w)


def pack(m, p):
    return json.dumps([m, [list(v.shape) for v in p]]).encode().ljust(128) + b"".join(
        v.detach().numpy().astype("<f4").tobytes() for v in p
    )


def restore(b):
    m, shapes = json.loads(b[:128])
    a = np.frombuffer(b, "<f4", offset=128)
    p = []
    for s in shapes:
        n = np.prod(s)
        p.append(t.from_numpy(a[:n].copy()).reshape(s))
        a = a[n:]
    assert not len(a)
    return m, p


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [953] if dev else [95301, 95302, 95303]:
        tr, val, ood = world(seed)
        rot = t.linalg.qr(t.randn(3, 3))[0]
        rot[:, 0] *= -1
        for m in MODES:
            t.manual_seed(seed + 100)
            p = [v.requires_grad_() for v in init(m)]
            opt = t.optim.Adam(p, lr=0.01)
            start = time.perf_counter()
            for _ in range(400):
                opt.zero_grad()
                (predict(m, p, *tr[:3]) - tr[3]).square().mean().backward()
                opt.step()
            fit = time.perf_counter() - start
            with t.no_grad():
                b = pack(m, p)
                args = restore(b)
                for name, (i, j, x, y) in zip(["held", "ood"], [val, ood]):
                    z = predict(*args, i, j, x)
                    t.testing.assert_close(z, predict(m, p, i, j, x), atol=0, rtol=0)
                    shift = t.tensor([2.0, -1.0, 0.5])
                    eq = max(
                        float(
                            (
                                predict(*args, i, j, (x @ r + shift) - shift) - z @ r
                            ).norm()
                            / z.norm()
                        )
                        for r in [rot, -rot]
                    )
                    start = time.perf_counter()
                    for _ in range(100):
                        predict(*args, i, j, x)
                    us = (time.perf_counter() - start) * 1e6 / 102400
                    rows.append(
                        dict(
                            seed=seed,
                            mode=m,
                            split=name,
                            bytes=len(b),
                            steps=400,
                            train=1536,
                            test=1024,
                            mac_batch=1024 * dict(basis=80, rank2=96).get(m, 32)
                            + 1024 * (m == "embedding"),
                            fit_s=fit,
                            us=us,
                            error=float((z - y).norm() / y.norm()),
                            equiv=eq,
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
            *[
                np.mean(
                    [
                        [r[k] for k in ("bytes", "error", "equiv", "us")]
                        for r in rows
                        if r["mode"] == m and r["split"] == s
                    ],
                    0,
                )
                .round(8)
                .tolist()
                for s in ["held", "ood"]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
