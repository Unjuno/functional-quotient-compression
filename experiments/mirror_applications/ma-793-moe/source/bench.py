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


def encode(w, g, m):
    if m == "full":
        return pack(g, w)
    b = torch.linalg.svd(w, full_matrices=False).Vh[: 2 if m == "half" else 4]
    return pack(
        g.norm(dim=0) / (2 * torch.pi) ** 0.5 if m == "static" else g, w @ b.T, b
    )


def predict(x, p, m, drop=None):
    a = p[0].expand(len(x), -1) if m == "static" else (x @ p[0]).relu()
    if m == "top1":
        v, i = a.max(1, True)
        a = torch.zeros_like(a).scatter_(1, i, v)
    a = a / 8
    if drop is not None:
        a[:, drop] = 0
    if m == "full":
        return torch.einsum("nb,bno->no", a, x @ p[1].view(-1, 32, 32)), a
    z = a @ p[1]
    if m == "fused":
        return torch.einsum("nb,bno->no", z, x @ p[2].view(-1, 32, 32)), a
    return (x[:, None] @ (z @ p[2]).view(-1, 32, 32)).squeeze(1), a


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(1024, 32)
    g = rand(32, 16) / 32**0.5
    w = rand(16, 4) @ rand(4, 1024) / 2 if kind == "aligned" else rand(16, 1024)
    for m in ["full", "mirror", "fused", "static", "top1", "half"]:
        raw = encode(w, g, m)
        p = load(raw)
        (out, a), e = timed(lambda: predict(x, p, m))
        if m == "full":
            ref = out
        ablate = [
            float((predict(x, p, m, i)[0] - out).norm() / out.norm()) for i in range(16)
        ]
        mac = (0 if m == "static" else 512) + (
            16 * 1056
            if m == "full"
            else len(p[2]) * (16 + 1024) + (128 if m == "fused" else 1024)
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - ref).norm() / ref.norm()),
            active=float((a > 0).float().sum(1).mean()),
            contributing=sum(v >= 0.03 for v in ablate),
            ablate=ablate,
            model=len(raw),
            mac=mac,
            sha=hashlib.sha256(raw).hexdigest(),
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
