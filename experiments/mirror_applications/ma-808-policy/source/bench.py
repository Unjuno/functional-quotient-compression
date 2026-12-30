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


def act(x, c, p, m):
    if m == "direct":
        return torch.tanh(torch.cat([x, c], 1) @ p[0]) @ p[1] + c * p[2]
    y = x @ p[0]
    if m == "static":
        return y
    z = c @ p[1]
    if m == "add":
        return y + z.tanh()
    if m == "bilinear":
        return y * (1 + z)
    return y * (1 + z.tanh())


def fit(x, c, y, m, ids):
    shapes = (
        [(16, 5), (5, 8), (8,)]
        if m == "direct"
        else [(8, 8)] * (1 if m == "static" else 2)
    )
    torch.manual_seed(808)
    p = [(0.1 * rand(*s)).requires_grad_() for s in shapes]
    opt = torch.optim.Adam(p, lr=0.02)
    for i in ids:
        opt.zero_grad()
        (act(x[i], c[i], p, m) - y[i]).square().mean().backward()
        opt.step()
    return [u.detach() for u in p]


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(5120, 8)
    c = rand(5120, 8)
    teacher = [rand(8, 8) / 8**0.5 for _ in range(2)]
    mode = "mirror" if kind == "aligned" else "add"
    y = act(x, c, teacher, mode)
    ids = torch.randint(4096, (600, 128))
    for m in ["teacher", "mirror", "direct", "add", "bilinear", "static"]:
        start = time.perf_counter()
        raw = pack(*(teacher if m == "teacher" else fit(x, c, y, m, ids)))
        train = time.perf_counter() - start
        p = load(raw)
        out, e = timed(
            lambda: act(x[4096:], c[4096:], p, mode if m == "teacher" else m)
        )
        err = (out - y[4096:]).square().mean(1).sqrt()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.square().mean().sqrt()),
            success=float((err <= 0.2).float().mean()),
            model=len(raw),
            mac=64 if m == "static" else 128,
            sha=hashlib.sha256(raw).hexdigest(),
            train_s=train,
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
