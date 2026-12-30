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


def encode(w, m):
    if m == "full":
        return pack(w)
    u = w.mean(0, True)
    if m == "shared":
        return pack(u)
    if m == "gain":
        return pack(u, (u * w).sum(1, True) / u.square().sum(1, True))
    z = w.transpose(0, 1).flatten(1) if m == "input" else w.flatten(1)
    b = torch.linalg.svd(z, full_matrices=False).Vh[: 2 if m == "half" else 4]
    return pack(z @ b.T, b)


def decode(p, m):
    if len(p) == 1:
        return p[0]
    if m == "gain":
        return p[0] * p[1]
    a = p[0] @ p[1]
    return a.view(32, 12, 16).transpose(0, 1) if m == "input" else a.view(12, 32, 16)


def predict(x, p, m, v):
    ids = (x @ decode(p, m)).argmax(-1)
    return (x.unsqueeze(-2) @ v[ids]).squeeze(-2), ids


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(12, 1024, 32)
    pool = pack(rand(16, 32, 16) / 32**0.5)
    (v,) = load(pool)
    w = (
        (rand(12, 4) @ rand(4, 512) / 2).view(12, 32, 16)
        if kind == "aligned"
        else rand(12, 32, 16)
    )
    for m in ["full", "mirror", "half", "shared", "input", "gain"]:
        raw = encode(w, m)
        p = load(raw)
        (out, j), e = timed(lambda: predict(x, p, m, v))
        loadvec = torch.nn.functional.one_hot(j, 16).float().mean(1)
        if m == "full":
            target = out.softmax(-1)
            ref = loadvec
            ids = j
        nll = -(target * out.log_softmax(-1)).sum(-1).mean()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(nll),
            tv=float((loadvec - ref).abs().sum(1).mean() / 2),
            hit=float((j == ids).float().mean()),
            cv=float(loadvec.std(1, unbiased=False).mean() * 16),
            model=len(raw) + len(pool),
            router=len(raw),
            mac=1024,
            sha=hashlib.sha256(raw + pool).hexdigest(),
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
