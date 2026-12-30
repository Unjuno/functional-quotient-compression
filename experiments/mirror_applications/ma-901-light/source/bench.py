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


def xyz():
    a, b = torch.meshgrid(
        (torch.arange(32) + 0.5) * torch.pi / 32,
        torch.arange(64) * torch.pi / 32,
        indexing="ij",
    )
    return torch.stack([a.sin() * b.cos(), a.sin() * b.sin(), a.cos()], 2).view(-1, 3)


def rays():
    a = torch.linspace(-1, 1, 48)
    x, z = torch.meshgrid(a, a, indexing="ij")
    ok = x * x + z * z < 1
    x, z = x[ok], z[ok]
    phi = (
        torch.atan2(x, (1 - x * x - z * z).sqrt())[None]
        + torch.arange(12)[:, None] * 0.51
    )
    return (z.acos() * 32 / torch.pi).long() * 64 + (
        phi * 32 / torch.pi
    ).round().long() % 64


def factor(t, r):
    u, s, v = torch.linalg.svd(t, full_matrices=False)
    return [u[:, :r] * s[:r], v[:r]]


def render(m, p):
    idx = rays()
    if m == "joint":
        y = (p[0] @ p[1]).view(12, 2048, 3)
    else:
        if m == "dense":
            v = p[1]
        elif m == "plane":
            v = (p[1] @ p[2]).view(12, 2048, 3)
        else:
            shade = p[2] if m == "gain" else p[2] @ p[3]
            v = p[1] * shade[:, :, None]
        y = v * p[0][(-torch.arange(12)) % 4, None]
    return y[torch.arange(12)[:, None], idx]


def run(seed, kind):
    torch.manual_seed(seed)
    alb = 0.2 + 0.55 * torch.rand(2048, 3)
    g = 0.8 + 0.3 * torch.rand(4, 3)
    light = torch.nn.functional.normalize(rand(12, 3), dim=1)
    shade = 0.65 + 0.3 * light @ xyz().T
    shadow = 0.25 + 0.75 * torch.rand(12, 2048)
    truth = alb * (shade if kind == "aligned" else shade * shadow)[:, :, None]
    obs = truth[:, None] * g[None, :, None]
    seen = (torch.arange(12)[:, None] + torch.arange(4)) % 4 != 0
    v = (
        obs[seen].view(12, 3, 2048, 3) / g[torch.where(seen)[1]].view(12, 3, 1, 3)
    ).mean(1)
    a = v.mean(0)
    h = (v * a).sum(-1) / a.square().sum(-1)
    joint = torch.stack([obs[:, i][seen[:, i]].mean(0) for i in range(4)])[
        (-torch.arange(12)) % 4
    ]
    ref = render("dense", [g, truth])
    for m, q in dict(
        mirror=[g, a, *factor(h, 4)],
        dense=[g, v],
        gain=[g, a, h.mean(1, True)],
        plane=[g, *factor(v.flatten(1), 4)],
        rank2=[g, a, *factor(h, 2)],
        joint=factor(joint.flatten(1), 4),
    ).items():
        raw = pack(*q)
        p = load(raw)
        y, e = timed(lambda: render(m, p))
        mse = (y - ref).square().mean()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=mse.item(),
            psnr=float(-10 * mse.clamp_min(1e-12).log10()),
            model=len(raw),
            mul=12
            * 2048
            * dict(mirror=10, rank2=8, gain=6, plane=15, joint=12, dense=3)[m],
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
