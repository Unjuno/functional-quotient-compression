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


def pairs(x):
    return torch.view_as_complex(x.reshape(2, -1, 16, 2).contiguous())


def rotate(x, a):
    return torch.view_as_real(
        pairs(x) * torch.polar(torch.ones_like(a), a)[:, None]
    ).flatten(2)


def fit(x, y):
    return (pairs(x).conj() * pairs(y)).sum(1).angle()


def ridge(x, y):
    z = torch.cat([x, torch.ones_like(x[:, :, :1])], 2)
    return torch.linalg.solve(z.mT @ z + 0.001 * torch.eye(33), z.mT @ y)


def translate(x, p):
    if not p:
        return x
    a = p[0]
    if a.ndim == 2:
        return rotate(x, a)
    if a.size(1) == 33:
        return x @ a[:, :32] + a[:, 32:]
    return x @ a


def attend(x, q):
    return (q @ x[0].T / 32**0.5).softmax(-1) @ x[1]


def run(seed, kind):
    torch.manual_seed(seed)
    x = rand(2, 768, 32)
    a = rand(2, 16)
    w = rotate(torch.eye(32).repeat(2, 1, 1), a)
    perturb = rand(2, 32, 32) / 32**0.5
    if kind == "stress":
        w += 0.25 * perturb
    y = x @ w
    q = rand(128, 32)
    target = attend(y[:, 256:], q)
    for m in ["target", "identity", "mirror", "ridge", "pairfit", "dense"]:
        raw = pack(y[:, 256:] if m == "target" else x[:, 256:])
        (cache,) = load(raw)
        mapper = b""
        if m == "mirror":
            mapper = pack(a)
        if m == "dense":
            mapper = pack(w)
        if m == "ridge":
            mapper = pack(ridge(x[:, :256], y[:, :256]))
        if m == "pairfit":
            mapper = pack(fit(x[:, :256], y[:, :256]))
        p = load(mapper) if mapper else []
        v, g = timed(lambda: translate(cache, p))
        out, e = timed(lambda: attend(v, q))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - target).norm() / target.norm()),
            cache_error=float((v - y[:, 256:]).norm() / y[:, 256:].norm()),
            model=len(raw) + len(mapper),
            mapper=len(mapper),
            mac=0 if not p else 128 if p[0].ndim == 2 else 2048,
            sha=hashlib.sha256(raw + mapper).hexdigest(),
            map_s=g,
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
