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


def layout():
    g = torch.linspace(0, 1, 64)
    centers = torch.cartesian_prod(
        torch.linspace(0.125, 0.875, 4), torch.linspace(1 / 6, 5 / 6, 3)
    ) + 0.025 * rand(12, 2)
    ids = torch.cdist(torch.cartesian_prod(g, g), centers).argmin(1).view(64, 64)
    neighbor = ids.clone()
    for axis in (0, 1):
        for d in (-1, 1):
            shifted = ids.roll(d, axis)
            shifted.select(axis, 0 if d == 1 else -1).copy_(
                ids.select(axis, 0 if d == 1 else -1)
            )
            neighbor = torch.where(shifted != ids, shifted, neighbor)
    return ids.flatten(), neighbor.flatten()


def encode(t, m):
    if m == "full":
        return [t]
    u = t.mean(0, True)
    if m == "shared":
        return [u.expand(1, -1)]
    b = torch.linalg.svd(t - u, full_matrices=False).Vh[: 1 if m == "half" else 3]
    return [u, (t - u) @ b.T, b]


def apply(x, w):
    return (x[:, None] @ w.view(-1, 16, 32)).squeeze(1)


def read(p, x, q, m, j):
    a, *v = p
    w = v[0].expand(12, -1) if len(v) == 1 else v[0] + v[1] @ v[2]
    if m == "oracle":
        return apply(x, w[j]), j
    score = q @ a.T
    ids = score.argmax(1)
    z = (score / 0.1).softmax(1) @ w if m == "soft" else w[ids]
    return apply(x, z), ids


def run(seed, kind):
    torch.manual_seed(seed)
    j, k = layout()
    edge = j != k
    a = torch.nn.functional.normalize(rand(12, 16), dim=1)
    q = 0.8 * a[j] + 0.2 * a[k] + 0.07 * rand(4096, 16)
    if kind == "stress":
        q += 1.3 * a[0]
    x = rand(4096, 16)
    t = rand(1, 512) + rand(12, 3) @ rand(3, 512) / 3**0.5
    y = apply(x, t[j])
    for m in ["full", "mirror", "shared", "half", "oracle", "soft"]:
        raw = pack(a, *encode(t, m))
        p = load(raw)
        extra = j.numpy().tobytes() if m == "oracle" else b""
        idx = torch.tensor(np.frombuffer(extra, "i8")) if extra else None
        (out, r), e = timed(lambda: read(p, x, q, m, idx))
        diff = out - y
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(diff.norm() / y.norm()),
            edge=float(diff[edge].norm() / y[edge].norm()),
            hit=float((r == j).float().mean()),
            share=float(torch.bincount(r).max() / len(r)),
            model=len(raw) + len(extra),
            mac=512 + (0 if m == "oracle" else 192) + (6144 if m == "soft" else 0),
            sha=hashlib.sha256(raw + extra).hexdigest(),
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
