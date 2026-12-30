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


def encode(t, m):
    if m == "full":
        return [t]
    u = t.mean(0)
    if m == "shared":
        return [u]
    if m == "gate":
        return [u] + [
            (a * b).sum(1, True) / b.square().sum()
            for a, b in zip(
                t.split([32, 256, 256, 256], 1), u.split([32, 256, 256, 256])
            )
        ]
    if m == "separate":
        return sum([encode(a, "mirror") for a in t.split([32, 256, 256, 256], 1)], [])
    b = torch.linalg.svd(t - u, full_matrices=False).Vh[: 2 if m == "half" else 4]
    return [u, (t - u) @ b.T, b]


def decode(p):
    if len(p) == 1:
        return p[0].expand(24, 800)
    if len(p) == 5:
        return torch.cat(
            [a * b for a, b in zip(p[0].split([32, 256, 256, 256]), p[1:])], 1
        )
    if len(p) == 12:
        return torch.cat([decode(p[i : i + 3]) for i in range(0, 12, 3)], 1)
    return p[0] + p[1] @ p[2]


def scan(t, x, w):
    a = t[:, :32].exp()
    b, c, z = (
        x @ t[:, 32:].reshape(24, 3, 8, 32).transpose(1, 2).reshape(24, 8, 96)
    ).chunk(3, -1)
    r = torch.exp(-a[:, None] * torch.nn.functional.softplus(z))
    h = torch.zeros_like(a)
    history = []
    for j in range(x.size(1)):
        h = r[:, j] * h + (1 - r[:, j]) * b[:, j]
        history.append(h)
    h = torch.stack(history, 1)
    return (h * c) @ w, r.max(), h.abs().max()


def run(seed, kind):
    torch.manual_seed(seed)
    t = 0.2 * rand(800) + 0.17 * (
        rand(24, 4) @ rand(4, 800) / 2 if kind == "aligned" else rand(24, 800)
    )
    x = rand(24, 512, 8)
    w = rand(32, 16) / 4
    target = scan(t, x, w)[0].softmax(-1)
    for m in ["full", "shared", "mirror", "half", "separate", "gate"]:
        start = time.perf_counter()
        raw = pack(w, *encode(t, m))
        fit = time.perf_counter() - start
        out, *p = load(raw)
        y, r, h = scan(decode(p), x, out)
        e = -(target * y.log_softmax(-1)).sum(-1)
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            scan(decode(p), x, out)
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(e.mean()),
            rho=float(r),
            peak=float(h),
            model=len(raw),
            scan_mac=1280,
            sha=hashlib.sha256(raw).hexdigest(),
            fit_s=fit,
            eval_s=statistics.median(ts),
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
