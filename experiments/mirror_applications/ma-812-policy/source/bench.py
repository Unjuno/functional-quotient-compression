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


def compile_options(p, m):
    u, a, b, j = p
    j = j.long()
    if m == "full":
        return []
    if m == "reverse":
        j = j.flip(1)
    if m == "first":
        j = j[:, :1]
    if m == "sum":
        return [a[j].sum(1), b[j].sum(1)]
    if m == "dense":
        a = u @ a @ u.T
        b = b @ u.T
    d = a.size(-1)
    w = torch.eye(d)
    v = torch.zeros(1, 1, d)
    for ids in j.T:
        r = torch.eye(d) + a[ids]
        w = w @ r
        v = v @ r + b[ids, None]
    return [w - torch.eye(d), v[:, 0]]


def apply(x, p, c, m, stress):
    u, a, b, j = p
    if m == "full":
        for ids in j.long().T:
            x = x + ((x @ u) @ a[ids] + b[ids, None]) @ u.T
            if stress:
                x = x.tanh()
        return x
    w, v = c
    y = x + x @ w + v[:, None] if m == "dense" else x + ((x @ u) @ w + v[:, None]) @ u.T
    return y.tanh() if stress else y


def run(seed, kind):
    torch.manual_seed(seed)
    raw = pack(
        torch.linalg.qr(rand(32, 6)).Q,
        0.15 * rand(16, 6, 6) / 6**0.5,
        0.15 * rand(16, 6),
        torch.randint(16, (128, 4)).float(),
    )
    p = load(raw)
    x = rand(128, 64, 32)
    for m in ["full", "mirror", "sum", "reverse", "dense", "first"]:
        c, t = timed(lambda: compile_options(p, m))
        tmp = pack(*c) if c else b""
        if c:
            c = load(tmp)
        out, e = timed(lambda: apply(x, p, c, m, kind == "stress"))
        if m == "full":
            ref = out
        err = (out - ref).square().mean(2).sqrt()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            success=float((err <= 0.01).float().mean()),
            model=len(raw),
            compiled=len(tmp),
            mac=1680 if m == "full" else 1024 if m == "dense" else 420,
            sha=hashlib.sha256(raw + tmp).hexdigest(),
            compile_s=t,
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
