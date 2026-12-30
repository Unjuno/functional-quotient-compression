import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)


def fit(x):
    d = x[:1]
    for _ in range(15):
        i = torch.cdist(x, d).min(1).values.argmax()
        d = torch.cat([d, x[i : i + 1]])
    for _ in range(30):
        i = torch.cdist(x, d).argmin(1)
        d = torch.stack(
            [x[i == j].mean(0) if (i == j).any() else d[j] for j in range(16)]
        )
    return d.half().float()


def nib(x):
    a = x.numpy().astype("u1").reshape(-1, 2)
    return ((a[:, 0] << 4) | a[:, 1]).tobytes()


def pack(m, w, z, books):
    n = len(z)
    b = json.dumps([m, n, 64, 16]).encode().ljust(128) + w.numpy().tobytes()
    if books:
        ids = []
        for d, x in zip(books, z.chunk(len(books), 1)):
            b += d.half().numpy().tobytes()
            ids.append(torch.cdist(x, d).argmin(1))
        b += nib(torch.stack(ids, 1))
        if m in ("vq", "pq"):
            return b
        z = z - books[0][ids[0]]
    if m == "mirror":
        i = z.abs().topk(2).indices
        b += nib(i)
        z = z.gather(1, i)
    k = 127 if m in ("eight", "mirror") else 7
    s = (z.abs().amax(1, keepdim=True) / k).clamp_min(1e-6).half()
    q = (z / s).round().clamp(-k, k)
    return (
        b
        + s.numpy().tobytes()
        + (nib(q + 8) if k == 7 else q.numpy().astype("i1").tobytes())
    )


def load(raw):
    m, n, *_ = json.loads(raw[:128])
    pos = 128

    def read(k, t):
        nonlocal pos
        v = np.frombuffer(raw, t, k, pos)
        pos += v.nbytes
        return torch.tensor(v).float()

    def ids(k):
        a = read(k // 2, "u1").long()
        return torch.stack([a >> 4, a & 15], 1).reshape(n, -1)

    w = read(32, "f").reshape(2, 16)
    z = torch.zeros(n, 16)
    if m in ("vq", "pq", "mirror", "dense"):
        r = 4 if m == "pq" else 1
        d = read(256, "f2").reshape(r, 16, -1)
        j = ids(n * r)
        z = torch.cat([d[k, j[:, k]] for k in range(r)], 1)
    if m not in ("vq", "pq"):
        if m == "mirror":
            i = ids(2 * n)
        s = read(n, "f2")[:, None]
        if m == "mirror":
            z.scatter_add_(1, i, read(n * 2, "i1").reshape(n, 2) * s)
        elif m == "eight":
            z += read(n * 16, "i1").reshape(n, 16) * s
        else:
            z += (ids(n * 16) - 8) * s
    assert pos == len(raw)
    return w, z


def basis(w):
    return torch.sin(torch.arange(64)[:, None] * w[0] + w[1])


def run(seed, kind):
    torch.manual_seed(seed)
    w = torch.stack([torch.arange(1, 17) * torch.pi / 32, torch.rand(16) * 6.28])
    centers = torch.randn(16, 16)
    z = centers[torch.randint(16, (1536,))]
    e = torch.randn_like(z)
    mask = torch.rand_like(z).topk(2).indices
    z += (
        e
        if kind == "stress"
        else torch.zeros_like(e).scatter_(1, mask, e.gather(1, mask))
    )
    y = z @ basis(w).T
    start = time.perf_counter()
    codes = y @ torch.linalg.pinv(basis(w).T)
    fit_s = time.perf_counter() - start
    d = [fit(codes[:1024])]
    pq = [fit(x) for x in codes[:1024].chunk(4, 1)]
    for m in ["vq", "mirror", "dense", "four", "eight", "pq"]:
        sizes = []
        errors = []
        for n in [32, 128, 512]:
            raw = pack(
                m,
                w,
                codes[1024 : 1024 + n],
                pq if m == "pq" else d if m in ("vq", "mirror", "dense") else [],
            )
            sizes.append(len(raw))
            u, v = load(raw)
            t = y[1024 : 1024 + n]
            errors.append(
                float((v @ basis(u).T - t).square().mean() / t.square().mean())
            )
        times = []
        for _ in range(7):
            start = time.perf_counter()
            v @ basis(u).T
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=errors[-1],
            curve=errors,
            model=sizes[-1],
            sizes=sizes,
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            fit_s=fit_s,
            mac=1024,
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
