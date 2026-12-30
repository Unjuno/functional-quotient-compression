import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def pack(m, ids, p):
    h = json.dumps([m, ids, [a.shape for a in p]], separators=(",", ":")).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(a.astype("<f4").tobytes() for a in p)


def load(b):
    m, ids, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for shape in shapes:
        a = np.frombuffer(b, "<f4", int(np.prod(shape)), i).reshape(shape)
        parts.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, ids, parts


import torch

torch.set_num_threads(1)


def train(x, y, a, init, z, idx, route):
    w = init.clone().requires_grad_()
    z = z.clone().requires_grad_()
    opt = torch.optim.Adam([w, z], lr=0.03)
    for i, r in zip(idx, route):
        opt.zero_grad()
        loss = (torch.tanh(x[i] @ a + z[r]) @ w - y[i]).square().mean()
        loss.backward()
        opt.step()
    return w.detach(), z.detach()


def distill(h, w, z):
    target = (torch.tanh(h + z[:, None]) @ w).mean(0)
    c = z.mean(0, keepdim=True).requires_grad_()
    opt = torch.optim.Adam([c], lr=0.01)
    for _ in range(80):
        opt.zero_grad()
        loss = (torch.tanh(h + c) @ w - target).square().mean()
        loss.backward()
        opt.step()
    return c.detach()


def decode(buf, x):
    _, _, [base, a, w, z] = load(buf)
    return x @ base + (np.tanh(x @ a + z[:, None]) @ w).mean(0)


def run(seed, kind):
    torch.manual_seed(seed)
    base, a, w, init = [
        torch.randn(*s) * 0.25 for s in [(16, 16), (16, 8), (8, 16), (8, 16)]
    ]
    x, cal, q = [torch.randn(n, 16) for n in (512, 256, 1024)]
    bias = torch.randn(8) * 0.5
    y = torch.tanh(x @ a + bias) @ w + torch.randn(512, 16) * (
        0.1 if kind == "aligned" else 0.8
    )
    target = (q @ base + torch.tanh(q @ a + bias) @ w).numpy()
    idx = torch.randint(512, (200, 64))
    route = torch.randint(4, (200, 64))
    z = torch.randn(4, 8) * 0.5
    t = time.perf_counter()
    u, c = train(x, y, a, init, z, idx, route)
    mix_s = time.perf_counter() - t
    t = time.perf_counter()
    single = train(x, y, a, init, z[:1], idx, route * 0)
    single_s = time.perf_counter() - t
    t = time.perf_counter()
    d = distill(cal @ a, u, c)
    extra = time.perf_counter() - t
    for m in ["ensemble", "average", "weight", "single", "mirror"]:
        v, h = (
            single
            if m == "single"
            else (
                u,
                dict(
                    ensemble=c,
                    average=c.mean(0, keepdim=True),
                    weight=torch.stack(list(c)).mean(0, keepdim=True),
                    mirror=d,
                ).get(m),
            )
        )
        b = pack(m, [], [j.numpy() for j in [base, a, v, h]])
        test = q.numpy()
        pred = decode(b, test)
        ts = []
        if m == "ensemble":
            ref = pred
        for _ in range(11):
            t = time.perf_counter()
            decode(b, test)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(np.mean((target - pred) ** 2)),
            imitation=float(np.mean((ref - pred) ** 2)),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=single_s if m == "single" else mix_s + extra * (m == "mirror"),
            mac=1024 * (384 + 128 * len(h)),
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
