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


def flat(k):
    return torch.cat([k[0].repeat_interleave(16, 0), k[1].repeat(16, 1)], 1)


def route(k, q):
    if k.ndim == 2:
        return (q @ k.T).argmax(1)
    return (q[:, :16] @ k[0].T).argmax(1) * 16 + (q[:, 16:] @ k[1].T).argmax(1)


def encode(k, t, m):
    key = flat(k) if m in ("flat", "flatcode") else k
    if m in ("full", "flat"):
        return [key, t]
    if m == "add":
        a = t.view(16, 16, -1)
        return [key, a.mean(1), a.mean(0) - t.mean(0)]
    b = torch.linalg.svd(t, full_matrices=False).Vh[: 4 if m == "half" else 8]
    return [key, t @ b.T, b]


def execute(p, q, x, m):
    j = route(p[0], q)
    if m == "add":
        w = p[1][j // 16] + p[2][j % 16]
    elif len(p) == 3:
        w = p[1][j] @ p[2]
    else:
        w = p[1][j]
    return j, x @ w.view(-1, 16, 16)


def run(seed, kind):
    torch.manual_seed(seed)
    k = torch.nn.functional.normalize(rand(2, 16, 16), dim=-1)
    q = flat(k) + 0.07 * rand(256, 32)
    t = rand(256, 8) @ rand(8, 256) / 8**0.5 if kind == "aligned" else rand(256, 256)
    x = rand(256, 32, 16)
    y = x @ t.view(-1, 16, 16)
    for m in ["flat", "full", "mirror", "half", "flatcode", "add"]:
        start = time.perf_counter()
        raw = pack(*encode(k, t, m))
        fit = time.perf_counter() - start
        p = load(raw)
        j, z = execute(p, q, x, m)
        e = ((z - y).square().sum((1, 2)) / y.square().sum((1, 2))).sqrt()
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            execute(p, q, x, m)
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(e.mean()),
            recall=float((e <= 0.05).float().mean()),
            hit=float((j == torch.arange(256)).float().mean()),
            model=len(raw),
            lookup=p[0].numel(),
            decode=p[2].numel() if m in ("half", "mirror", "flatcode") else 0,
            apply_mac=8192,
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
