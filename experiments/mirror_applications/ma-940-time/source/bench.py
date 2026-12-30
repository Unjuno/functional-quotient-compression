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


import os
from torch import nn


def net():
    return nn.Sequential(
        nn.Linear(16, 192),
        nn.Unflatten(1, (4, 6, 8)),
        nn.GELU(),
        nn.Conv2d(4, 32, 3, padding=1),
        nn.PixelShuffle(2),
        nn.GELU(),
        nn.Conv2d(8, 12, 3, padding=1),
        nn.PixelShuffle(2),
        nn.Sigmoid(),
    )


def interp(z, t, ids):
    b = torch.searchsorted(ids, t).clamp(1, len(ids) - 1)
    a = b - 1
    return torch.lerp(
        z[a], z[b], ((t - ids[a]) / (ids[b] - ids[a])).view(-1, *([1] * (z.ndim - 1)))
    )


def code(m, z, t, ids):
    if m == "sin":
        u = t[:, None] * torch.pi / 131 * 2 ** torch.arange(8)
        return torch.cat([u.sin(), u.cos()], 1)
    if m == "content":
        return interp(z, t, ids)
    if m == "nearest":
        return z[(t / 4).round().long()]
    i = t // 4
    s = (t % 4)[:, None] / 4
    if m == "linear":
        return torch.lerp(z[i], z[i + 1], s)
    a, b, c, d = [z[(i + j).clamp(0, 33)] for j in (-1, 0, 1, 2)]
    return b + 0.5 * s * (
        c - a + s * (2 * a - 5 * b + 4 * c - d + s * (3 * (b - c) + d - a))
    )


def run(seed, kind):
    torch.manual_seed(seed)
    if seed == 940000:
        x = torch.rand(132, 3, 24, 32)
    else:
        raw = Path(os.environ["VIDEO"]).read_bytes()
        assert (
            hashlib.sha256(raw).hexdigest()
            == "ebb4c92a71f5a023b982e0eee19e062e04abccb13a63d352f45f52ec134ce872"
        )
        x = (
            torch.tensor(np.frombuffer(raw, "uint8"))
            .view(132, 24, 32, 3)
            .permute(0, 3, 1, 2)
            / 255
        )
    i = torch.arange(132)
    mask = i % 4 == 2 if kind == "aligned" else (i >= 48) & (i < 64)
    ids, t = i[~mask], i[mask]
    for m in ["mirror", "linear", "sin", "content", "nearest", "blend"]:
        torch.manual_seed(seed)
        start = time.perf_counter()
        if m == "blend":
            raw = b"RGB".ljust(128) + (x[ids] * 255).round().byte().numpy().tobytes()
            data = (
                torch.tensor(np.frombuffer(raw, "uint8", offset=128)).view(
                    -1, 3, 24, 32
                )
                / 255
            )
            fn = lambda: interp(data, t, ids)
        else:
            f = net()
            batches = ids[torch.randint(len(ids), (400, 16))]
            z = nn.Parameter(rand(34, 16))
            if m == "content":
                a = x[ids].flatten(1)
                a = a - a.mean(0)
                z = a @ torch.linalg.svd(a, full_matrices=False).Vh[:16].T
            if m == "sin":
                z = torch.empty(0)
            opt = torch.optim.Adam([*f.parameters(), z], lr=0.006)
            for j in batches:
                loss = (f(code(m, z, j, ids)) - x[j]).square().mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            raw = pack(z.detach(), *[a.detach() for a in f.parameters()])
            z, *w = load(raw)
            f.requires_grad_(False)
            for a, b in zip(f.parameters(), w):
                a.copy_(b)
            fn = lambda: f(code(m, z, t, ids))
        fit_s = time.perf_counter() - start
        y, e = timed(fn)
        err = y - x[t]
        smooth = (
            (2 * err).square().mean()
            if kind == "aligned"
            else torch.diff(err, n=2, dim=0).square().mean()
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(-10 * err.square().mean().log10()),
            smooth=float(smooth.sqrt()),
            model=len(raw),
            mac=0 if m == "blend" else 3072 + 48 * 4 * 32 * 9 + 192 * 8 * 12 * 9,
            fit_s=fit_s,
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
