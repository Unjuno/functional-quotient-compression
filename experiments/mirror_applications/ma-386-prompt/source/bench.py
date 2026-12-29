import numpy as np, json, statistics, hashlib, time, sys, csv
from pathlib import Path


def norm(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-10)


def err(y, z):
    return float(((y - z) ** 2).sum() / (z * z).sum())


def pack(m, parts):
    h = json.dumps(
        [m, [[p.shape, p.dtype.str] for p in parts]], separators=(",", ":")
    ).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(p.tobytes() for p in parts)


def load(b):
    m, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for s, d in shapes:
        a = np.frombuffer(b, d, int(np.prod(s)), i).reshape(s)
        parts.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, parts


import torch as t

t.set_num_threads(1)


def encode(m, w, r):
    if m == "full":
        p = [w]
    elif m == "int8":
        scale = abs(w).max(1, keepdims=True) / 127
        p = [(w / scale).round().astype("i1"), scale]
    else:
        mean = w.mean(0)
        u, s, v = np.linalg.svd(w - mean, full_matrices=False)
        p = [mean, u[:, :4] * s[:4], v[:4]]
    return pack(m, p if m == "uniform" else [r, *p])


def soft(x):
    a = np.exp(x - x.max(1, keepdims=True))
    return a / a.sum(1, keepdims=True)


def forward(x, m, p, oracle=None):
    if m == "uniform":
        q = np.full((len(x), 16), 1 / 16, "f")
    else:
        r, *p = p
        q = soft(x @ r) if oracle is None else oracle
    if m == "hard":
        q = np.eye(16, dtype="f")[q.argmax(1)]
    if m == "full":
        return q @ p[0], q
    if m == "int8":
        return q @ (p[0] * p[1]), q
    return p[0] + (q @ p[1]) @ p[2], q


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(16, 4) @ t.randn(4, 64) / 2 + 0.03 * t.randn(16, 64)
    stress = t.randn(16, 64)
    if kind == "stress":
        w = stress
    teacher = t.randn(16, 16) * 0.4
    xs = t.randn(300, 64, 16)
    test = t.randn(2048, 16)
    ys = (xs @ teacher).softmax(-1) @ w
    oracle = (test @ teacher).softmax(-1).numpy()
    y = oracle @ w.numpy()
    r = t.zeros(16, 16, requires_grad=True)
    opt = t.optim.Adam([r], lr=0.03)
    start = time.perf_counter()
    for x, z in zip(xs, ys):
        opt.zero_grad()
        ((x @ r).softmax(-1) @ w - z).square().mean().backward()
        opt.step()
    train = time.perf_counter() - start
    for m in ["uniform", "hard", "full", "int8", "mirror"]:
        b = encode(m, w.numpy(), r.detach().numpy())
        state = load(b)
        times = []
        for _ in range(39):
            start = time.perf_counter()
            out, q = forward(test.numpy(), *state)
            times.append(time.perf_counter() - start)
        ideal = forward(test.numpy(), *state, oracle)[0]
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err(out, y),
            oracle=err(ideal, y),
            agreement=float((q.argmax(1) == oracle.argmax(1)).mean()),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0 if m == "uniform" else 300,
            train_s=0 if m == "uniform" else train,
            eval_s=statistics.median(times[8:]),
            examples=2048,
            mac_per_example=dict(full=1280, int8=1280, uniform=320).get(m, 576),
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
