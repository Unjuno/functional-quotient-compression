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
    if m == "mirror":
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


def correct(d, rows, orthogonal):
    v = d.flatten()
    if orthogonal:
        v = v - t.linalg.pinv(rows, rtol=1e-6) @ (rows @ v)
    else:
        g = rows.mean(0)
        v = v - g * (v @ g).clamp_max(0) / g.square().sum().clamp_min(1e-30)
    return v.view_as(d)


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

    def score(j, v):
        return float((y[j, -512:] - v).square().sum() / y[j, -512:].square().sum())

    start_b = b + 0.2 * t.randn_like(b) / 32**0.5
    draws = t.randint(64, (4, 80, 32))
    for m in [
        "reset",
        "carry",
        "fullReplay",
        "full",
        "lora",
        "generated",
        "joint",
        "replay",
        "lock",
        "extra",
        "conflict",
        "orthogonal",
    ]:
        mode = {
            "joint": "mirror",
            "replay": "mirror",
            "lock": "mirror",
            "extra": "mirror",
            "conflict": "mirror",
            "orthogonal": "mirror",
            "fullReplay": "reset",
        }.get(m, m)
        base = start_b.clone()
        ps = []
        acq = []
        opt = None
        elapsed = 0
        memory = 0
        extra = m in ("extra", "conflict", "orthogonal")
        hits = 0
        for j in range(4):
            if j == 0 or mode not in ("reset", "carry"):
                p = (
                    base.clone()
                    if mode in ("reset", "carry", "full")
                    else t.zeros(dict(lora=128, generated=2).get(m, 16))
                )
                if m == "lora":
                    p[:64] = f[0].flatten()
                ps.append(p)
            params = [p.requires_grad_()]
            if mode == "mirror":
                base.requires_grad_(m != "lock" or j == 0)
                if base.requires_grad:
                    params.append(base)
            if opt is None or m != "carry":
                opt = t.optim.Adam(params, lr=0.03)
            replay = j > 0 and m in ("replay", "fullReplay")
            start = time.perf_counter()
            if replay or (extra and j):
                bank = t.stack([x[:j, :64], y[:j, :64]], dim=2).contiguous()
                memory = len(bank.numpy().tobytes())
                tasks = t.Generator().manual_seed(key + j)
                ids = t.randint(j, (80, 32), generator=tasks)
            for u in range(80):
                opt.zero_grad()
                sl = slice(u * 64, u * 64 + (32 if replay else 64))
                loss = (model(mode, base, p, f, x[j, sl]) - y[j, sl]).square().mean()
                if replay:
                    ix = ids[u]
                    old = bank[ix, draws[j, u]]
                    q = t.stack(ps[:-1]).detach()[ix] if m == "replay" else p
                    loss = (
                        loss
                        + (model(mode, base, q, f, old[:, 0]) - old[:, 1])
                        .square()
                        .mean()
                    ) / 2
                if extra and j:
                    oldloss = [
                        (rotate(bank[k, :, 0] @ base, ps[k].detach()) - bank[k, :, 1])
                        .square()
                        .mean()
                        for k in range(j)
                    ]
                    if m == "extra":
                        loss = 0.5 * (loss + t.stack(oldloss).mean())
                    else:
                        rows = t.stack(
                            [t.autograd.grad(q, base)[0].flatten() for q in oldloss]
                        )
                        before = base.detach().clone()
                loss.backward()
                opt.step()
                if extra and j and m != "extra":
                    with t.no_grad():
                        d = before - base
                        hits += int(rows.mean(0) @ d.flatten() < 0)
                        base.copy_(before - correct(d, rows, m == "orthogonal"))
            elapsed += time.perf_counter() - start
            state = sum(
                v.numel() * v.element_size()
                for a in opt.state.values()
                for v in a.values()
            )
            acq.append(score(j, load(export(mode, base, ps, key))(j, x[j, -512:])))
        buf = export(mode, base, ps, key)
        pred = load(buf)
        with t.no_grad():
            scores = []
            for j in range(4):
                v = pred(j, x[j, -512:])
                t.testing.assert_close(
                    v,
                    model(mode, base, ps[j % len(ps)], f, x[j, -512:]),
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
        steps = 320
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
            optimizer_final=state,
            replay_bytes=memory,
            updates=steps,
            conflicts=hits,
            svd_calls=240 if m == "orthogonal" else 0,
            train_forward_macs=(steps + 480 * extra) * 64 * mac,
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
        if r["mode"] in ("extra", "conflict", "orthogonal"):
            print(r["kind"], r["nmse"], r["model"])
