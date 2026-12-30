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


def encode(t, m):
    a = t[:16]
    u = a.mean(0, True)
    if m == "full":
        return pack(t)
    if m == "shared":
        return pack(u)
    if m == "private":
        return pack(a, t[16:, :1024])
    if m == "nearest":
        return pack(a, torch.cdist(t[16:, :1024], a[:, :1024]).argmin(1).float())
    b = torch.linalg.svd(a - u, full_matrices=False).Vh[: 1 if m == "half" else 3]
    z = (t[16:, :1024] - u[:, :1024]) @ torch.linalg.pinv(b[:, :1024])
    return pack(u, b, torch.cat([(a - u) @ b.T, z]))


def decode(p, m):
    if m == "shared":
        return p[0].expand(24, -1)
    if m == "full":
        return p[0]
    if m == "nearest":
        return torch.cat([p[0], p[0][p[1].long()]])
    if m == "private":
        return torch.cat(
            [p[0], torch.cat([p[1], p[0].mean(0)[1024:].expand(8, -1)], 1)]
        )
    return p[0] + p[2] @ p[1]


def graph(t, x, i, r):
    j = torch.arange(24)[:, None, None]
    w = t.view(24, 12, 16, 16)[j, r]
    return torch.einsum("dnei,dneij->dnej", x[j, i], w).mean(2)


def run(seed, kind):
    torch.manual_seed(seed)
    u = rand(1, 3072)
    t = (u + rand(24, 3) @ rand(3, 3072) / 3**0.5) / 4
    v = (u + rand(8, 3072)) / 4
    if kind == "stress":
        t[16:] = v
    entities = pack(rand(24, 128, 16))
    (x,) = load(entities)
    i = torch.randint(128, (24, 128, 8))
    r = torch.randint(4, 12, (24, 128, 8))
    ref = graph(t, x, i, r)
    for m in ["full", "mirror", "half", "shared", "nearest", "private"]:
        raw = encode(t, m)
        p = load(raw)
        out, e = timed(lambda: graph(decode(p, m), x, i, r))
        pre = (
            decode(load(encode(t[:16], m)), m)[:16]
            if m not in ("nearest", "private")
            else t[:16]
        )
        drift = float((decode(p, m)[:16] - pre).abs().max())
        err = (out - ref).norm(dim=(1, 2)) / ref.norm(dim=(1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err[16:].mean()),
            source=float(err[:16].mean()),
            drift=drift,
            model=len(raw),
            entities=len(entities),
            mac=24 * 128 * 8 * 256,
            sha=hashlib.sha256(raw + entities).hexdigest(),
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
