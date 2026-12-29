import torch as t, numpy as np, json, sys, time, csv, hashlib
from pathlib import Path

t.set_num_threads(1)


def rotate(x, a):
    u, v = x[..., ::2], x[..., 1::2]
    c, s = a.cos(), a.sin()
    return t.stack([c * u - s * v, s * u + c * v], -1).flatten(-2)


def basis(seed):
    g = t.Generator().manual_seed(seed)
    return t.randn(32, 2, generator=g) / 32**0.5, t.randn(2, 32, generator=g) / 32**0.5


def model(m, b, p, f, x):
    if m in ("reset", "carry", "full"):
        return x @ p
    y = x @ b
    if m == "frozen":
        return y
    if m in (
        "natural",
        "mixedDiagonal",
        "diag",
        "scalar",
        "initial",
        "momentum",
        "mirror",
        "project",
        "stream",
        "bank",
    ):
        return rotate(y, p)
    if m == "lora":
        return y + (x @ p[:64].view(32, 2)) @ p[64:].view(2, 32)
    if m == "generated":
        return y + ((x @ f[0]) * p) @ f[1]
    return y * (1 + (p.repeat_interleave(2) if m == "pair" else p))


def export(m, b, ps, key):
    a = ([b] if m not in ("reset", "carry", "full") else []) + ps
    h = json.dumps([m, key, [list(x.shape) for x in a]]).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(x.detach().numpy().tobytes() for x in a)


def load(buf):
    m, key, sh = json.loads(buf[:128])
    z = t.from_numpy(np.frombuffer(buf, "<f4", offset=128).copy())
    a = [x.view(s) for x, s in zip(z.split([int(np.prod(s)) for s in sh]), sh)]
    b = None if m in ("reset", "carry", "full") else a.pop(0)
    f = basis(key)
    return lambda j, x: model(m, b, a[j % len(a)] if a else None, f, x)


def pull(g, h, q, full):
    d = q.T @ (h[:, None] * q)
    v = q.T @ g
    return q @ (t.linalg.solve(d, v) if full else v / d.diag().clamp_min(1e-6))


def metric(b, x):
    return (x @ b).square().reshape(-1, 16, 2).sum(-1).mean(0) / 16


def project(b, p, x, y):
    w = rotate(b, p)
    delta = x @ w - y
    g = x.T @ delta * (2 / delta.numel())
    return (g[:, 1::2] * w[:, ::2] - g[:, ::2] * w[:, 1::2]).sum(0)


def advance(p, g, state):
    a, v, clock = state
    clock.add_(1)
    a.lerp_(g, 0.1)
    v.mul_(0.999).addcmul_(g, g, value=0.001)
    p.addcdiv_(
        a,
        (v / (1 - 0.999 ** int(clock[1]))).sqrt() + 1e-8,
        value=-0.03 / (1 - 0.9 ** int(clock[0])),
    )


def run(seed, kind, skill):
    t.manual_seed(seed)
    b = t.randn(32, 32) / 32**0.5
    scales = t.exp(t.randn(4, 1, 32) * 0.5)
    if skill:
        scales.fill_(1)
    x = t.randn(4, 6912, 32) * scales
    w = b.repeat(4, 1, 1)
    if skill:
        for j in range(4):
            w[j] = b.view(32, 16, 2)[:, t.randperm(16)].reshape(32, 32)
    w = rotate(w, t.rand(4, 1, 16) * 2 - 1)
    if kind == "private":
        w = t.randn_like(w) / 32**0.5
    y = x @ w
    key = seed + 1000000
    f = basis(key)
    qmat = t.linalg.qr(
        t.randn(16, 16, generator=t.Generator().manual_seed(key + 1000000))
    ).Q

    def score(j, v):
        return float((y[j, -512:] - v).square().sum() / y[j, -512:].square().sum())

    for m in [
        "frozen",
        "reset",
        "carry",
        "full",
        "lora",
        "generated",
        "pair",
        "project",
        "natural",
        "mixedDiagonal",
        "diag",
        "scalar",
        "initial",
        "momentum",
        "stream",
        "bank",
        "mirror",
    ]:
        ps = []
        early = []
        geometry = m in (
            "natural",
            "mixedDiagonal",
            "diag",
            "scalar",
            "initial",
            "momentum",
        )

        @t.no_grad()
        def check():
            early.append(score(j, model(m, b, p, f, x[j, -512:])))

        states = []
        custom = m in ("project", "stream", "bank")
        acq = []
        opt = None
        state = 0
        elapsed = 0
        for j in range(4):
            if m != "frozen":
                if j == 0 or m not in ("reset", "carry"):
                    p = (
                        b.clone()
                        if m in ("reset", "carry", "full")
                        else t.zeros(dict(lora=128, generated=2, gain=32).get(m, 16))
                    )
                    if m == "lora":
                        p[:64] = f[0].flatten()
                    ps.append(p)
                if geometry:
                    start = time.perf_counter()
                    cache = []
                    if m == "momentum":
                        cache = [t.zeros_like(p), t.zeros(1, dtype=t.int32)]
                    for u in range(80):
                        sl = slice(u * 64, (u + 1) * 64)
                        g = project(b, p, x[j, sl], y[j, sl])
                        if m != "initial" or u == 0:
                            h = metric(b, x[j, sl])
                            if m == "scalar":
                                h = h.mean()
                            if m == "initial":
                                cache = [h]
                        g = (
                            pull(g, h, qmat, m == "natural")
                            if m in ("natural", "mixedDiagonal")
                            else g / h.clamp_min(1e-6)
                        )
                        if m == "momentum":
                            cache[0].lerp_(g, 0.1)
                            cache[1].add_(1)
                            g = cache[0] / (1 - 0.9 ** int(cache[1]))
                        p.add_(g, alpha=-0.25)
                        if u == 7:
                            check()
                    elapsed += time.perf_counter() - start
                    state = sum(len(v.numpy().tobytes()) for v in cache)
                    acq.append(score(j, load(export(m, b, ps, key))(j, x[j, -512:])))
                    continue
                if custom:
                    start = time.perf_counter()
                    if m == "stream" and states:
                        states[0][0].zero_()
                        states[0][2][0] = 0
                    else:
                        if m != "bank":
                            states.clear()
                        states.append(
                            (
                                t.zeros_like(p),
                                t.zeros_like(p),
                                t.zeros(2, dtype=t.int32),
                            )
                        )
                    for u in range(80):
                        sl = slice(u * 64, (u + 1) * 64)
                        advance(p, project(b, p, x[j, sl], y[j, sl]), states[-1])
                        if u == 7:
                            check()
                    elapsed += time.perf_counter() - start
                    state = sum(len(v.numpy().tobytes()) for row in states for v in row)
                    acq.append(score(j, load(export(m, b, ps, key))(j, x[j, -512:])))
                    continue
                if opt is None or m != "carry":
                    opt = t.optim.Adam([p.requires_grad_()], lr=0.03)
                start = time.perf_counter()
                for u in range(80):
                    sl = slice(u * 64, (u + 1) * 64)
                    opt.zero_grad()
                    loss = (model(m, b, p, f, x[j, sl]) - y[j, sl]).square().mean()
                    loss.backward()
                    opt.step()
                    if u == 7:
                        check()
                elapsed += time.perf_counter() - start
                state = sum(v.numel() * v.element_size() for v in opt.state[p].values())
            acq.append(score(j, load(export(m, b, ps, key))(j, x[j, -512:])))
        buf = export(m, b, ps, key)
        pred = load(buf)
        with t.no_grad():
            scores = []
            for j in range(4):
                v = pred(j, x[j, -512:])
                t.testing.assert_close(
                    v,
                    model(m, b, ps[j % len(ps)] if ps else None, f, x[j, -512:]),
                    rtol=0,
                    atol=0,
                )
                scores.append(score(j, v))
            start = time.perf_counter()
            for _ in range(50):
                for j in range(4):
                    pred(j, x[j, -512:])
            wall = (time.perf_counter() - start) / 50
        mac = 1024 + 128 * (m in ("lora", "generated"))
        steps = 320 * (m != "frozen")
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=np.mean(scores),
            acquisition=np.mean(acq),
            forget=np.mean(np.subtract(scores[:3], acq[:3])),
            final=scores,
            initial=acq,
            model=len(buf),
            bytes_per_task=len(buf) / 4,
            optimizer=state,
            updates=steps,
            early=np.mean(early or acq),
            basis_macs=steps * (4096 + 512) if m in ("natural", "mixedDiagonal") else 0,
            solves=steps if m == "natural" else 0,
            metric_macs=(4 if m == "initial" else steps) * 64 * 1024 if geometry else 0,
            train_forward_macs=steps * 64 * mac,
            projected_gradient_macs=steps * (64 * 1024 + 1024)
            if custom or geometry
            else 0,
            eval_macs=2048 * mac,
            train_s=elapsed,
            eval_s=wall,
            sha=hashlib.sha256(buf).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for s in p[stage]["worlds_or_seeds"]
        for k in ["aligned", "private"]
        for r in run(s, k, p["title"] == "new-skill")
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as h:
            writer = csv.DictWriter(h, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for r in rows:
        if r["mode"] in (
            "natural",
            "mixedDiagonal",
            "diag",
            "scalar",
            "initial",
            "momentum",
            "mirror",
            "project",
            "stream",
            "bank",
        ):
            print(r["kind"], r["nmse"], r["model"])
