import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)


def pairs():
    a, b = torch.cartesian_prod(torch.arange(8), torch.arange(8)).T
    return a[a != b], b[a != b]


def pack(m, d):
    if m in ["mirror", "midpoint", "sequential", "reverse"]:
        u, s, v = torch.linalg.svd(d.flatten(1), full_matrices=False)
        p = [u * s, v]
    else:
        p = [d]
    return json.dumps([m, 8, 8, len(p)]).encode().ljust(128) + b"".join(
        t.numpy().tobytes() for t in p
    )


def load(raw):
    m, _, _, k = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return m, [z[:64].reshape(8, 8), z[64:].reshape(8, 64)] if k == 2 else [
        z.reshape(8, 8, 8)
    ]


def apply(x, d):
    return x + x @ d


def execute(x, a, b, m, p):
    if m in ("mirror", "midpoint"):
        c = p[0][a] + p[0][b]
        if m == "midpoint":
            c = c / 2
        return apply(x, (c @ p[1]).reshape(-1, 8, 8))
    if m in ("sequential", "reverse"):
        d = (p[0] @ p[1]).reshape(8, 8, 8)
        if m == "reverse":
            a, b = b, a
        return apply(apply(x, d[a]), d[b])
    d = p[0]
    v = d[a] + d[b]
    if m == "product":
        v += d[a] @ d[b]
    return apply(x, v)


def run(seed, kind):
    torch.manual_seed(seed)
    d = torch.randn(8, 8, 8) * (0.5 if kind == "aligned" else 1) / 8**0.5
    train = torch.randn(128, 8)
    fit = torch.linalg.pinv(train) @ (apply(train, d) - train)
    x = torch.randn(256, 8)
    a, b = pairs()
    y = apply(apply(x, d[a]), d[b])
    mid = (apply(x, d[a]) + apply(x, d[b])) / 2
    rev = apply(apply(x, d[b]), d[a])
    for m in ["mirror", "sequential", "delta", "reverse", "midpoint", "product"]:
        raw = pack(m, fit)
        bank = load(raw)
        pred = execute(x, a, b, *bank)
        target = mid if m == "midpoint" else y
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            execute(x, a, b, *bank)
            ts.append(time.perf_counter() - start)
        seq = m in ("sequential", "reverse")
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((pred - target).square().mean() / (target - x).square().mean()),
            order_gap=float((rev - y).square().mean() / (y - x).square().mean()),
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(ts),
            execute_mac=128 if seq else 64,
            setup_mac=4096 if seq else 0 if m == "delta" else 56 * 512,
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
