import torch as t, numpy as np, json, csv, sys, time, hashlib
from pathlib import Path

t.set_num_threads(1)
modes = ["shared", "embedding", "gain", "shift", "flat", "film", "mirror"]


def init(m):
    w = t.randn(16) * 0.05
    if m == "embedding":
        return [t.randn(12, 4) * 0.1, t.randn(24, 16) * 0.2, t.zeros(16), w]
    if m == "shared":
        return [w]
    return [w, t.zeros(36 if m == "flat" else 12, dict(film=32, shift=1).get(m, 2))]


def energy(m, p, i, j, r):
    if m not in ("shared", "embedding"):
        c = p[1][6 * i + j] if m == "flat" else p[1][i] + p[1][6 + j]
        if m in ("mirror", "shift", "flat"):
            r = r - c[:, 0, None]
            if m != "shift":
                r = 1.5 + (r - 1.5) * c[:, 1, None].exp()
    h = t.exp(-0.5 * ((r[..., None] - t.linspace(0.3, 3.3, 16)) / 0.22) ** 2)
    if m == "embedding":
        e = t.cat([p[0][i], p[0][6 + j]], 1)
        return (h @ p[1][:16] + (e @ p[1][16:] + p[2])[:, None]).tanh() @ p[3]
    if m == "film":
        h = h * (1 + c[:, None, :16]) + c[:, None, 16:]
    z = h @ p[0]
    return z * (1 + c[:, 0, None]) + c[:, 1, None] if m == "gain" else z


def evaluate(fn, x, train=False):
    x = x.detach().requires_grad_()
    e = fn((x[:, :, 0] - x[:, :, 1]).norm(dim=-1))
    return e, -t.autograd.grad(e.sum(), x, create_graph=train)[0]


def world(seed, noise):
    t.manual_seed(seed)
    a = 0.4 * t.rand(12, 3) - 0.2
    jitter = t.randn(6, 6) * noise
    s, j = t.cartesian_prod(t.arange(6), t.arange(6)).T

    def batch(mask, n):
        i, k = s[mask], j[mask]
        b = (a[i] + a[6 + k])[:, None]
        v = t.nn.functional.normalize(t.randn(len(i), n, 3), dim=-1) * (
            1 + 1.5 * t.rand(len(i), n, 1)
        )
        x = t.stack([v, t.zeros_like(v)], 2)

        def teacher(r):
            y = (-b[:, :, 2].exp() * (r - 1.5 - b[:, :, 0] - jitter[i, k, None])).exp()
            return b[:, :, 1].exp() * (y * y - 2 * y)

        e, f = evaluate(teacher, x)
        return i, k, x, e.detach(), f

    return batch(s != j, 32), batch(s == j, 128)


def payload(m, p):
    b = json.dumps(
        [m, 0.3, 3.3, 16, 0.22, 1.5, [list(a.shape) for a in p]]
    ).encode().ljust(128) + b"".join(a.detach().numpy().tobytes() for a in p)
    n, *_, sh = json.loads(b[:128])
    v = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    q = [a.view(d) for a, d in zip(v.split([t.Size(d).numel() for d in sh]), sh)]
    return b, n, q


def run(stage):
    rows = []
    for seed in [998] if stage == "development" else [99801, 99802, 99803]:
        for noise in [0, 0.08]:
            tr, te = world(seed, noise)
            for m in modes:
                t.manual_seed(seed + 100)
                p = [a.requires_grad_() for a in init(m)]
                opt = t.optim.Adam(p, lr=0.02)
                i, j, x, e, f = tr
                start = time.perf_counter()
                for _ in range(400):
                    u, v = evaluate(lambda r: energy(m, p, i, j, r), x, True)
                    loss = (u - e).square().mean() + 0.1 * (v - f).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                fit = time.perf_counter() - start
                b, n, q = payload(m, p)
                for a, c in zip(p, q):
                    assert t.equal(a, c)
                i, j, x, e, f = te

                def predict(x):
                    return evaluate(lambda r: energy(n, q, i, j, r), x)

                u, v = predict(x)
                rot = t.tensor([[0.0, 1, 0], [-1, 0, 0], [0, 0, 1]])
                _, w = predict(x @ rot + 1)
                start = time.perf_counter()
                for _ in range(20):
                    predict(x)
                us = (time.perf_counter() - start) * 1e6 / (20 * 768)
                rows.append(
                    dict(
                        seed=seed,
                        noise=noise,
                        mode=m,
                        bytes=len(b),
                        energy=float((u.detach() - e).abs().mean()),
                        force=float((v - f).abs().mean()),
                        cov=float((w - v @ rot).norm() / v.norm()),
                        balance=float(v.sum(2).abs().max()),
                        train=960,
                        test=768,
                        updates=400,
                        radial=16,
                        head_mac=272 if m == "embedding" else 16,
                        fit_s=fit,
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
                        [v[h] for h in ["bytes", "energy", "force", "cov", "us"]]
                        for v in rows
                        if v["mode"] == m and v["noise"] == k
                    ],
                    0,
                )
                .round(7)
                .tolist()
                for k in [0, 0.08]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
