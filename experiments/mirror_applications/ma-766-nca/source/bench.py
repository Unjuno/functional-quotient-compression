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


import torch.nn.functional as F


def blur(x):
    return F.avg_pool2d(F.pad(x, (2,) * 4, mode="circular"), 5, 1)


def data(n, test=False, stress=False):
    y = blur(blur(rand(8, n, 24, 24)))
    a, b = torch.meshgrid(torch.arange(24), torch.arange(24), indexing="ij")
    phase = torch.randint(12, (8, n, 1, 1)) * 2 + int(test)
    width = torch.tensor([2, 4] * 4)[:, None, None, None]
    mask = (
        torch.stack([a, b, a + b, a - b]).repeat_interleave(2, 0)[:, None] - phase
    ) % 24 < width
    if stress:
        mask = blur(rand(*y.shape)) > 0.2
    return y, mask


def features(x):
    return torch.stack(
        [
            x.roll((-i, -j), (-2, -1))
            for i in range(-2, 3)
            for j in range(-2, 3)
            if i or j
        ],
        -1,
    )


def fit(y, mask):
    z = features(y.masked_fill(mask, 0)) * mask[..., None]
    z = z.flatten(1, 3)
    t = y.flatten(1)[..., None]
    g = z.mT @ z
    h = z.mT @ t

    def solve(a, b):
        return torch.linalg.solve(a + 0.01 * torch.eye(24), b).squeeze(-1)

    return solve(g, h), solve(g.sum(0, True), h.sum(0, True))


def encode(w, u, m):
    if m == "full":
        return [w]
    if m == "pooled":
        return [u]
    if m == "diffuse":
        return [
            torch.tensor(
                [
                    [
                        1.0 if abs(i) + abs(j) == 1 else 0
                        for i in range(-2, 3)
                        for j in range(-2, 3)
                        if i or j
                    ]
                ]
            )
            / 4
        ]
    v = w.mean(0, True)
    b = torch.linalg.svd(w - v, full_matrices=False).Vh[: 1 if m == "half" else 2]
    z = (w - v) @ b.T
    return [v, z.roll(2, 0) if m == "wrong" else z, b]


def rollout(p, y, mask):
    w = p[0] if len(p) == 1 else p[0] + p[1] @ p[2]
    kernel = torch.zeros(8, 25)
    kernel[:, torch.arange(25) != 12] = w
    x = y.masked_fill(mask, 0)
    out = []
    for _ in range(12):
        v = F.conv2d(
            F.pad(x.transpose(0, 1), (2,) * 4, mode="circular"),
            kernel.view(8, 1, 5, 5),
            groups=8,
        ).transpose(0, 1)
        x = torch.where(mask, 0.5 * (x + v), x)
        out.append(x)
    return torch.stack(out)


def run(seed, kind):
    torch.manual_seed(seed)
    w, u = fit(*data(32))
    y, mask = data(16, True, kind == "stress")
    for m in ["full", "mirror", "pooled", "half", "diffuse", "wrong"]:
        raw = pack(*encode(w, u, m))
        p = load(raw)
        out, e = timed(lambda: rollout(p, y, mask))
        err = ((out - y) * mask).norm(dim=(-2, -1)) / (y * mask).norm(dim=(-2, -1))
        steps = torch.where(err <= 0.35, torch.arange(1, 13)[:, None, None], 13).amin(0)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err[-1].mean()),
            success=float((err[-1] <= 0.35).float().mean()),
            steps=float(steps.float().mean()),
            model=len(raw),
            mac=12 * 128 * 576 * 25,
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
