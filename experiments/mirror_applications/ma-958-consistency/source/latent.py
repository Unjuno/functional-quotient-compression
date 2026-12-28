import numpy as np, torch as t, sys, csv, time, json, hashlib
from pathlib import Path

t.set_num_threads(1)
modes = ["plain", "free", "even", "skip", "mirror", "private"]


def init(m):
    p = [t.randn(8, 16) * 0.25, t.zeros(16), t.randn(8, 16) * 0.25, t.zeros(8, 1)]
    if m in ("skip", "mirror", "private"):
        p.append(t.ones(8, 16 if m == "private" else 1) * 0.1)
    return p


def model(m, p, x):
    a, b, w, c = p[:4]
    h = (x @ a + b).tanh()

    def dot(v, u):
        return (v * u[:, None]).sum(-1)

    if m in ("plain", "free") and not t.is_grad_enabled():
        return dot(h, w) + c, 0
    r = x.clone()
    r[:, :, 0] *= -1
    g = (r @ a + b).tanh()
    even = (h + g) / 2
    odd = (h - g) / 2
    z = dot(h if m in ("free", "plain") else even, w) + c
    if m == "mirror":
        z = z + p[4] * dot(odd, w)
    if m == "private":
        z = z + dot(odd, p[4])
    if m == "skip":
        z = z + p[4] * x[:, :, 0]
    return z, (h - g).square().mean() if t.is_grad_enabled() else 0


def pack(m, p):
    b = m.encode().ljust(64) + b"".join(a.detach().numpy().tobytes() for a in p)
    n = b[:64].decode().strip()
    with t.random.fork_rng():
        s = init(n)
    q = [
        a.view_as(d)
        for a, d in zip(
            t.frombuffer(bytearray(b[64:]), dtype=t.float32).split(
                [d.numel() for d in s]
            ),
            s,
        )
    ]
    return b, n, q


def ece(p, y):
    j = (10 * p).long().clamp_max(9)
    return sum((p[j == k] - y[j == k]).sum().abs() for k in range(10)) / p.numel()


def run(stage):
    rows = []
    for seed in [958] if stage == "development" else [95801, 95802, 95803]:
        t.manual_seed(seed)
        x = t.randn(8, 2176, 8)
        u = t.rand(8, 2176)
        for strength in [0, 1]:
            y = (
                u
                < (
                    2
                    * (
                        x[:, :, 1]
                        + x[:, :, 2] * x[:, :, 3]
                        + strength * x[:, :, 0] * t.linspace(-1, 1, 8)[:, None]
                    )
                ).sigmoid()
            ).float()
            for m in modes:
                t.manual_seed(seed + 100)
                p = [a.requires_grad_() for a in init(m)]
                opt = t.optim.Adam(p, lr=0.02)
                start = time.perf_counter()
                for _ in range(200):
                    z, r = model(m, p, x[:, :128])
                    loss = (
                        t.nn.functional.binary_cross_entropy_with_logits(z, y[:, :128])
                        + (0.1 if m != "plain" else 0) * r
                    )
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                fit = time.perf_counter() - start
                with t.no_grad():
                    b, n, q = pack(m, p)
                    a = x[:, 128:]
                    ref = y[:, 128:]
                    z = model(n, q, a)[0].sigmoid()
                    assert t.equal(z, model(m, p, a)[0].sigmoid())
                    start = time.perf_counter()
                    for _ in range(30):
                        model(n, q, a)[0].sigmoid()
                    us = (time.perf_counter() - start) * 1e6 / (30 * 16384)
                    rows.append(
                        dict(
                            seed=seed,
                            strength=strength,
                            mode=m,
                            bytes=len(b),
                            accuracy=float(((z > 0.5) == ref).float().mean()),
                            ece=float(ece(z, ref)),
                            brier=float((z - ref).square().mean()),
                            train=1024,
                            test=16384,
                            updates=200,
                            fit_s=fit,
                            us=us,
                            mac=144
                            if m in ("plain", "free")
                            else 272
                            + 16 * (m in ("mirror", "private"))
                            + (m in ("mirror", "skip")),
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
                        [v[h] for h in ["bytes", "accuracy", "ece", "us"]]
                        for v in rows
                        if v["strength"] == u and v["mode"] == m
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for u in [0, 1]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
