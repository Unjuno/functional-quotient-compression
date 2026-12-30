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


def rotate(x, a):
    c = a.cos()[:, None]
    s = a.sin()[:, None]
    u, v = x[..., ::2], x[..., 1::2]
    return torch.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


def apply(x, p, m):
    if m == "mirror":
        x = rotate(x, p[1])
    if m == "gauge":
        x = rotate(rotate(x, p[1]), -p[1])
    if m in ("full", "dense"):
        x = x @ p[1]
    if m == "gain":
        x = x * p[1][:, None]
    return x.tanh() @ p[0]


def fit(x, y, w, m):
    a = {
        "mirror": torch.zeros(24, 16),
        "gain": torch.ones(24, 32),
        "dense": torch.eye(32).repeat(24, 1, 1),
    }[m].requires_grad_()
    opt = torch.optim.Adam([a], lr=0.04)
    for _ in range(300):
        opt.zero_grad()
        (apply(x, [w, a], m) - y).square().mean().backward()
        opt.step()
    return a.detach()


def run(seed, kind):
    torch.manual_seed(seed)
    w = torch.linalg.qr(rand(32, 32)).Q
    x = rand(24, 384, 32)
    a = rotate(torch.eye(32)[None], torch.rand(24, 16) * 4 - 2)
    if kind == "stress":
        a, r = torch.linalg.qr(rand(24, 32, 32))
        a = a * r.diagonal(dim1=1, dim2=2).sign()[:, None]
    y = apply(x, [w, a], "full")
    for m in ["full", "mirror", "gauge", "tied", "dense", "gain"]:
        start = time.perf_counter()
        if m in ("mirror", "dense", "gain"):
            z = fit(x[:, :128], y[:, :128], w, m)
            if m == "mirror":
                angles = z
        raw = (
            pack(w)
            if m == "tied"
            else pack(w, a if m == "full" else angles if m == "gauge" else z)
        )
        train = time.perf_counter() - start
        p = load(raw)
        q = x[:, 128:]
        out, e = timed(lambda: apply(q, p, m))
        ref = y[:, 128:]
        base = q.tanh() @ w
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - ref).norm() / ref.norm()),
            change=float((out - base).norm() / base.norm()),
            model=len(raw),
            mac=1024
            + dict(full=1024, dense=1024, mirror=64, gauge=128, gain=32, tied=0)[m],
            sha=hashlib.sha256(raw).hexdigest(),
            train_s=train,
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
