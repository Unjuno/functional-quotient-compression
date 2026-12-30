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


def encode(t, m):
    if m == "full":
        return [t]
    if m == "separate":
        return sum([encode(a, "mirror") for a in t.chunk(2, 1)], [])
    u = t.mean(0, True)
    if m == "shared":
        return [u]
    if m == "gain":
        v = u.view(1, 2, 16, 16)
        return [v, (t.view(24, 2, 16, 16) * v).sum(2, True) / v.square().sum(2, True)]
    b = torch.linalg.svd(t - u, full_matrices=False).Vh[: 2 if m == "half" else 4]
    return [u, (t - u) @ b.T, b]


def decode(p):
    if len(p) == 6:
        return torch.cat([decode(p[:3]), decode(p[3:])], 1)
    if len(p) == 1:
        return p[0].expand(24, -1)
    if len(p) == 2:
        return (p[0] * p[1]).flatten(1)
    return p[0] + p[1] @ p[2]


def graph(p, x, i, r):
    w = decode(p[1:]).view(24, 2, 16, 16)[r]
    smooth = []
    for j in range(6):
        q = (x @ p[0]).view(-1, 1, 4, 4)
        k, v = torch.einsum("nei,nebij->nebj", x[i], w).unflatten(-1, (4, 4)).unbind(2)
        a = ((k * q).sum(-1) / 2).softmax(1)
        msg = v * a[..., None]
        if j == 0:
            first = msg
            div = float(a.var(-1).mean())
        x = 0.5 * x + 0.5 * torch.tanh(msg.sum(1).flatten(1))
        smooth.append(float(x.var(0).mean() / x.square().mean()))
    return x, first, div, smooth


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(256, 16)
    q = rand(16, 16) / 4
    i = torch.randint(256, (256, 8))
    r = torch.multinomial(1 / torch.arange(1, 25.0), 2048, True).view_as(i)
    rare = r >= 16
    t = (
        rand(1, 512)
        + 0.6 * (rand(24, 4) @ rand(4, 512) / 2 if kind == "aligned" else rand(24, 512))
    ) / 4
    for m in ["full", "mirror", "half", "shared", "gain", "separate"]:
        raw = pack(q, *encode(t, m))
        p = load(raw)
        (y, z, d, s), e = timed(lambda: graph(p, x, i, r))
        if m == "full":
            ref = y
            v = z[rare]
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((y - ref).norm() / ref.norm()),
            rare=float((z[rare] - v).norm() / v.norm()),
            edges=int(rare.sum()),
            div=d,
            smooth=s,
            final=s[-1],
            model=len(raw),
            mac=6 * (256 * 256 + 2048 * 544),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=e,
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
