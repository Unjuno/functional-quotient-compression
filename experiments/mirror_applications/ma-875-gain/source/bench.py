import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def pack(*p):
    return json.dumps([list(u.shape) for u in p]).encode().ljust(128) + b"".join(
        u.numpy().tobytes() for u in p
    )


def load(raw):
    s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return [v.reshape(t) for t, v in zip(s, z.split([int(np.prod(t)) for t in s]))]


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


def init(m):
    return torch.zeros(
        64, dict(mirror=16, delta=256, hebb=256, diag=32, block=64, zero=0)[m]
    )


def update(m, h, x, y):
    if m == "zero":
        return h
    if m == "diag":
        return h + torch.cat([(x * y).sum(0), x.square().sum(0)], 1)
    if m == "hebb":
        return h + x.transpose(0, 1).transpose(1, 2).bmm(y.transpose(0, 1)).flatten(1)
    if m == "mirror":
        for a, b in zip(x, y):
            h = h + 0.8 * a * (b - a * h)
        return h
    r = 4 if m == "block" else 16
    w = h.view(-1, r, r)
    for a, b in zip(x, y):
        k = a.reshape(-1, 1, r)
        w = w + 0.8 * k.transpose(1, 2) @ (b.reshape(-1, 1, r) - k @ w)
    return w.view(64, -1)


def read(m, h, x, n):
    if m == "zero":
        return torch.zeros_like(x)
    if m == "mirror":
        return x * h[:, None]
    if m == "diag":
        return x * (h[:, :16] / h[:, 16:].clamp_min(1e-12))[:, None]
    if m == "block":
        return torch.einsum(
            "bsij,bijh->bsih", x.view(64, -1, 4, 4), h.view(64, 4, 4, 4)
        ).flatten(2)
    return (x @ h.view(64, 16, 16)) * (16 / n if m == "hebb" else 1)


def run(seed, kind):
    torch.manual_seed(seed)
    raw = pack(torch.linalg.qr(rand(16, 16)).Q)
    q = load(raw)[0]
    a = torch.diag_embed(rand(64, 16))
    b = rand(64, 16, 16) / 4
    w = a if kind == "aligned" else b
    u = torch.nn.functional.normalize(rand(256, 64, 16), dim=-1)
    x = u @ q
    y = (x.transpose(0, 1) @ w).transpose(0, 1)
    z = rand(64, 64, 16) @ q
    target = z @ w
    for m in ["mirror", "delta", "hebb", "diag", "block", "zero"]:
        start = init(m)
        h, e = timed(lambda: update(m, start, u @ q, y))

        def early(s):
            return read(m, update(m, s, x[:8], y[:8]), z, 8)

        pred = early(start)
        old = h.roll(1, 0)
        carry = early(old)
        old.zero_()

        def err(p):
            return float((p - target).norm() / target.norm())

        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err(read(m, h, z, 256)),
            first=err(pred),
            carry=err(carry),
            reset=torch.equal(early(old), pred),
            model=len(raw),
            state=len(h[0].numpy().tobytes()),
            mul=256
            + dict(mirror=48, delta=528, hebb=256, diag=32, block=144, zero=0)[m],
            eval_s=e,
            sha=hashlib.sha256(raw + h.numpy().tobytes()).hexdigest(),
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
