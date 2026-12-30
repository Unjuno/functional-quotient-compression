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


def factor(w, r):
    u, s, v = torch.linalg.svd(w, full_matrices=False)
    return u[:, :r] * s[:r], v[:r]


def film(w):
    t = w.view(4, 64, 4)
    shape = torch.linalg.svd(t[:, :, 1:].transpose(0, 1), full_matrices=False).Vh[:, 0]
    a = torch.stack([(t[:, :, 1:] * shape).sum(-1), t[:, :, 0]], -1)
    return [*factor(a.flatten(1), 2), torch.cat([torch.zeros(64, 1), shape], 1)]


def forward(m, p, c, x):
    b = torch.stack([torch.ones_like(x), x, 2 * x * x - 1, 4 * x**3 - 3 * x], 2)
    if m == "static":
        return b.flatten(1) @ p[0]
    z = c @ p[0]
    if m == "film":
        scale, bias = (z @ p[1]).view(-1, 8, 8, 2).unbind(-1)
        return ((b[:, :, None, :] * p[2].view(8, 8, 4)).sum(-1) * scale + bias).sum(1)
    if m in ("mirror", "rank1"):
        y = b.flatten(1) @ p[1]
        return (y.view(-1, z.size(1), 8) * z[:, :, None]).sum(1)
    v = z if m == "full" else z @ p[1]
    return (b[:, :, None, :] * v.view(-1, 8, 8, 4)).sum(-1).sum(1)


def bank(v):
    return v.view(-1, 8, 8, 4).permute(1, 3, 0, 2).reshape(32, -1)


def run(seed, kind):
    torch.manual_seed(seed)
    t = rand(4, 2) @ rand(2, 256)
    w = rand(4, 256)
    if kind == "aligned":
        w = t
    c = rand(2048, 4)
    x = torch.rand(2048, 8) * 2 - 1
    ref = forward("full", [w], c, x)
    a, v = factor(w, 2)
    d, h = factor(w, 1)
    for m, q, mac in [
        ("full", [w], 1280),
        ("mirror", [a, bank(v)], 536),
        ("hyper", [a, v], 776),
        ("film", film(w), 584),
        ("static", [torch.zeros(32, 8)], 256),
        ("rank1", [d, bank(h)], 268),
    ]:
        raw = pack(*q)
        p = load(raw)
        y, e = timed(lambda: forward(m, p, c, x))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=((y - ref).norm() / ref.norm()).item(),
            model=len(raw),
            generator=4 * q[0].numel() if m != "static" else 0,
            mac=mac,
            eval_s=e,
            sha=hashlib.sha256(raw).hexdigest(),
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
