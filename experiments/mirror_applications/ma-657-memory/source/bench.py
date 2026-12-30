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


def write(k, d, t, u, m):
    b = d[:4] if m == "half" else d
    v = t.clone() if m == "full" else t @ b.T
    v[::2] = u if m == "full" else u @ b.T
    return pack(k, v) if m == "full" else pack(k, v, b)


def read(p, q, m):
    k, v = p[:2]
    scores = q @ k.T
    j = scores.argmax(1)
    if m == "oracle":
        j = torch.arange(len(k))
    a = (
        v[j]
        if m in ("oracle", "hard")
        else ((6 if m == "warm" else 24) * scores).softmax(1) @ v
    )
    return j, a if m == "full" else a @ p[2]


def run(seed, kind):
    torch.manual_seed(seed)
    d = torch.linalg.qr(rand(256, 8)).Q.T
    k = torch.nn.functional.normalize(rand(128, 32), dim=1)
    if kind == "stress":
        k[1::2] = k[::2]
    q = k + 0.08 * rand(128, 32)
    t = rand(128, 8) @ d
    u = rand(64, 8) @ d
    target = t.clone()
    target[::2] = u
    x = rand(128, 32, 16)
    y = x @ target.view(-1, 16, 16)
    for m in ["full", "mirror", "hard", "oracle", "warm", "half"]:
        start = time.perf_counter()
        raw = write(k, d, t, u, m)
        fit = time.perf_counter() - start
        p = load(raw)
        j, a = read(p, q, m)
        e = (
            ((x @ a.view(-1, 16, 16) - y) ** 2).sum((1, 2)) / y.square().sum((1, 2))
        ).sqrt()
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            read(p, q, m)
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(e.mean()),
            recall=float((e <= 0.05).float().mean()),
            old=float((e[1::2] <= 0.05).float().mean()),
            cat=float((e > 0.5).float().mean()),
            hit=float((j == torch.arange(128)).float().mean()),
            model=len(raw),
            mac=4096
            + (0 if m in ("hard", "oracle") else p[1].numel())
            + (0 if m == "full" else p[2].numel()),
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
