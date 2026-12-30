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


def ties(c, trim=True):
    if trim:
        j = c.abs().topk(c.size(-1) // 2).indices
        c = torch.zeros_like(c).scatter_(-1, j, c.gather(-1, j))
    aligned = c * c.sum(1, True) > 0
    return (c * aligned).sum(1) / aligned.sum(1).clamp_min(1)


def apply(x, p):
    if len(p) == 1:
        return x @ p[0]
    a, b, z = p
    return ((x @ a) * z[:, None]) @ b


def merge(m, a, b, c, s, y):
    if m == "ties":
        w = (a * c[:, :, None, :]) @ b
        return pack(ties(w.flatten(2)).reshape(-1, 64, 64))
    if m == "weighted":
        design = (((s @ a)[:, None] * c[:, :, None, :]) @ b).flatten(2)
        weights = torch.linalg.pinv(design.mT) @ y.flatten(1)[:, :, None]
        z = (weights * c).sum(1)
    elif m == "median":
        z = c.median(1).values
    elif m == "mean":
        z = c.mean(1)
    else:
        z = ties(c, m == "mirror")
    return pack(a, b, z)


def run(seed, kind):
    torch.manual_seed(seed)
    a, b = [torch.linalg.qr(rand(64, 16)).Q for _ in range(2)]
    b = b.T
    t = rand(32, 16).sign() * torch.zeros(32, 16).scatter_(
        1, rand(32, 16).topk(8).indices, 1.0
    )
    c = t[:, None] * (1 - 2 * (torch.rand(32, 5, 16) < 0.2).float()) + 0.1 * rand(
        32, 5, 16
    )
    target = t if kind == "aligned" else c.mean(1)
    x = rand(32, 132, 64)
    y = apply(x, [a, b, target])
    for m in ["mean", "ties", "mirror", "median", "weighted", "untrimmed"]:
        start = time.perf_counter()
        raw = merge(m, a, b, c, x[:, :4], y[:, :4])
        fit = time.perf_counter() - start
        p = load(raw)
        out, e = timed(lambda: apply(x[:, 4:], p))
        err = (out - y[:, 4:]).square().sum((1, 2)) / y[:, 4:].square().sum((1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            worst=float(err.max()),
            bad=float((err > 0.5).float().mean()),
            model=len(raw),
            mac=4096 if m == "ties" else 2048,
            sha=hashlib.sha256(raw).hexdigest(),
            fit_s=fit,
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
