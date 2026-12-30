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


def replay(m, p, order, x, y):
    n = dict(pooled=1, hash=4).get(m, 16)
    h = torch.zeros(n, 16, 16 if m == "dense" else 4)
    if m == "adapter":
        s = torch.zeros(16, 16, 16)
    if m == "tied":
        return torch.zeros(16, 16, 16), 0, 0.0
    leak = 0.0
    for k, u, v in zip(order, x, y):
        j = k % n
        b = v - u @ p[0]
        if m != "dense":
            b = b @ p[1]
        if m == "adapter":
            s[j] += u.T @ u
            h[j] += u.T @ b
        else:
            prev = h[j].clone()
            for a, t in zip(u, b):
                h[j] += 0.8 * torch.outer(a, t - a @ h[j]) / a.square().sum()
            leak = leak + (16 // n - 1) * (prev - h[j]).square().sum()
    size = len(h.numpy().tobytes())
    if m == "adapter":
        size += len(s.numpy().tobytes())
        h = torch.linalg.solve(s, h)
    z = h[torch.arange(16) % n]
    return z if m == "dense" else z @ p[1].T, size, float(leak) / (len(order) * 15)


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(16, 16) / 4
    q = torch.linalg.qr(rand(16, 4)).Q
    a = rand(16, 16, 4) @ q.T
    b = rand(16, 16, 16) / 2
    d = a if kind == "aligned" else b
    order = torch.cat([torch.randperm(16) for _ in range(24)])
    x = rand(len(order), 8, 16)
    y = x @ (w + d[order])
    test = rand(16, 64, 16)
    for m in ["mirror", "dense", "tied", "pooled", "hash", "adapter"]:
        raw = pack(w) if m in ["dense", "tied"] else pack(w, q)
        p = load(raw)
        (z, state, leak), e = timed(lambda: replay(m, p, order.tolist(), x, y))
        err = (test @ (d - z)).flatten(1).norm(dim=1) / (test @ d).flatten(1).norm(
            dim=1
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=((test @ (d - z)).norm() / (test @ d).norm()).item(),
            useful=int((err < 0.1).sum()),
            model=len(raw),
            state=state,
            total=state + len(raw),
            leak=leak,
            mac={"dense": 512, "tied": 0, "adapter": 640}.get(m, 384),
            eval_s=e,
            sha=hashlib.sha256(raw + z.numpy().tobytes()).hexdigest(),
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
