import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
bits = [2, 3, 4, 8]
rand = torch.randn


def rotation(sign, a):
    h = torch.ones(1, 1)
    for _ in range(5):
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)])
    h = h * sign[:, None] / 32**0.5
    x, y = h[:, ::2], h[:, 1::2]
    c, s = a.cos(), a.sin()
    return torch.stack([x * c + y * s, y * c - x * s], 2).reshape(32, 32)


def quant(x, b, dim):
    k = 2 ** (b - 1) - 1
    s = x.abs().amax(dim, keepdim=True).clamp_min(1e-9) / k
    return (x / s).round().clamp(-k, k), s


def infer(h, r, w, b):
    z = h if r is None else h @ r
    i, s = quant(z, b, 1)
    return (i * s) @ w


def calibrate(h, d, y, sign):
    def loss(r):
        i, s = quant(d if r is None else r.T @ d, 4, 0)
        return float((infer(h, r, i * s, 4) - y).square().mean())

    a = torch.zeros(16)
    for step in [0.25, 0.1]:
        for j in range(16):
            v = torch.eye(16)[j] * step
            a = min([a, a + v, a - v], key=lambda z: loss(rotation(sign, z)))
    return (sign, a) if loss(rotation(sign, a)) < loss(None) else None


def pack(m, a, r, g, ds, rots):
    raw = json.dumps([m, 16, 32, 16, 4, len(ds), g is not None]).encode().ljust(128)
    for t in [a, r] + ([g] if g is not None else []):
        raw += t.numpy().tobytes()
    for d, rot in zip(ds, rots):
        if m == "fp":
            return raw + d.numpy().tobytes()
        raw += bytes([int(rot is not None)])
        if rot:
            sign, ang = rot
            raw += np.packbits((sign > 0).numpy()).tobytes() + ang.numpy().tobytes()
            d = rotation(*rot).T @ d
        i, s = quant(d, 4, 0)
        z = (i.numpy().astype("u1") + 8).reshape(-1, 2)
        raw += s.numpy().tobytes() + ((z[:, 0] << 4) | z[:, 1]).tobytes()
    return raw


def load(raw):
    m, *_, n, g = json.loads(raw[:128])
    pos = 128

    def read(k, dtype="f"):
        nonlocal pos
        v = np.frombuffer(raw, dtype, k, pos)
        pos += v.nbytes
        return torch.tensor(v)

    a = read(512).reshape(16, 32)
    r = read(64).reshape(16, 4)
    gain = read(128).reshape(4, 32) if g else None
    bank = []
    for _ in range(n):
        if m == "fp":
            bank.append((None, read(512).reshape(32, 16), 0))
            break
        rot = None
        if read(1, "u1").item():
            sign = torch.tensor(np.unpackbits(read(4, "u1").numpy())).float() * 2 - 1
            rot = rotation(sign, read(16))
        s = read(16)
        z = read(256, "u1")
        w = (torch.stack([z >> 4, z & 15], 1).float().reshape(32, 16) - 8) * s
        bank.append((rot, w, 4))
    assert pos == len(raw)
    return a, r, gain, bank


def predict(x, a, r, g, bank):
    j = (x @ r).argmax(1)
    h = (x @ a).relu()
    if g is not None:
        h = h * g[j]
    if len(bank) == 1:
        return infer(h, *bank[0]) if bank[0][-1] else h @ bank[0][1]
    y = torch.empty_like(x)
    for k, b in enumerate(bank):
        y[j == k] = infer(h[j == k], *b)
    return y


def run(seed, kind):
    torch.manual_seed(seed)
    r = rand(16, 4)
    teacher = [
        rand(16, 32) / 4,
        r,
        torch.rand(4, 32) * 1.6 + 0.2,
        [(None, rand(32, 16) / 5, 0)],
    ]
    x, v, q = rand(1024, 16), rand(256, 16), rand(1024, 16) + (kind == "stress")
    y, t, target = [predict(z, *teacher) for z in [x, v, q]]
    sign = torch.sign(rand(32))
    for use in [False, True]:
        torch.manual_seed(seed + 1)
        a, d = (rand(16, 32) / 4).requires_grad_(), (rand(32, 16) / 5).requires_grad_()
        g = torch.ones(4, 32, requires_grad=True) if use else None
        opt = torch.optim.Adam([a, d] + ([g] if use else []), lr=0.02)
        for _ in range(350):
            opt.zero_grad()
            loss = (predict(x, a, r, g, [(None, d, 0)]) - y).square().mean()
            loss.backward()
            opt.step()
        a, d = a.detach(), d.detach()
        if use:
            g = g.detach()
        j = (v @ r).argmax(1)
        h = (v @ a).relu()
        for m in ["gain", "mirror", "folded", "fp"] if use else ["tied", "rotation"]:
            start = time.perf_counter()
            ds, rots = [d], [None]
            if m in ["mirror", "rotation"]:
                rots = [calibrate(h * g[j] if use else h, d, t, sign)]
            if m == "folded":
                ds = [d * u[:, None] for u in g]
                rots = [
                    calibrate(h[j == k], w, t[j == k], sign) for k, w in enumerate(ds)
                ]
            elapsed = time.perf_counter() - start
            raw = pack(m, a, r, None if m == "folded" else g, ds, rots)
            bank = load(raw)
            z = predict(q, *bank)
            ts = []
            for _ in range(7):
                start = time.perf_counter()
                predict(q, *bank)
                ts.append(time.perf_counter() - start)
            active = torch.tensor([u is not None for u in rots]).float()
            fraction = float(
                active.mean() if len(rots) == 1 else active[(q @ r).argmax(1)].mean()
            )
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                error=float((z - target).square().mean() / target.square().mean()),
                model=len(raw),
                sha=hashlib.sha256(raw).hexdigest(),
                eval_s=statistics.median(ts),
                search_s=elapsed,
                rotation_fraction=fraction,
                mac=1088 + 1024 * fraction,
                gain_mult=32 * int(bank[2] is not None),
            )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ("aligned", "stress")
        for r in run(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == "mirror":
            print(r)
