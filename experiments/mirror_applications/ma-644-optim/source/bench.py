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


def basis(g, r):
    return torch.linalg.svd(g, full_matrices=False).U[..., :r]


def project(g, m):
    if m == "full":
        return []
    if m == "independent":
        return [basis(g, 4)]
    if m == "random":
        return [torch.linalg.qr(rand(8, 48, 4)).Q]
    b = basis(g.transpose(0, 1).reshape(48, -1), 4 if m == "pooled" else 8)
    return [b, basis(b.T @ g, 4)] if m == "mirror" else [b]


def step(w, t, m, state):
    n, a, v, *parts = state
    i = int(n)
    g = w - t
    if i % 16 == 0:
        parts = project(g, m)
    q = parts[0] @ parts[1] if len(parts) == 2 else parts[0] if parts else None
    z = q.mT @ g if q is not None else g
    a = 0.9 * a + 0.1 * z
    v = 0.999 * v + 0.001 * z.square()
    i += 1
    u = (a / (1 - 0.9**i)) / ((v / (1 - 0.999**i)).sqrt() + 1e-8)
    return w - 0.025 * (q @ u if q is not None else u), [n + 1, a, v, *parts]


def init(m):
    a = torch.zeros(8, dict(full=48, wide=8).get(m, 4), 16)
    return [torch.zeros(1), a, a.clone()]


def run(seed, kind):
    torch.manual_seed(seed)
    b = torch.linalg.qr(rand(48, 8)).Q
    t = (
        (b @ rand(8, 8, 4) / 8**0.5 if kind == "aligned" else rand(8, 48, 4) / 48**0.5)
        @ rand(8, 4, 16)
        / 2
    )
    x = rand(256, 48)
    for m in ["full", "independent", "pooled", "mirror", "random", "wide"]:
        state = init(m)
        w = torch.zeros_like(t)
        start = time.perf_counter()
        for _ in range(96):
            w, state = step(w, t, m, state)
        train = time.perf_counter() - start
        raw = pack(w)
        opt = pack(*state)
        (w,) = load(raw)
        assert all(torch.equal(a, b) for a, b in zip(state, load(opt)))
        y = x @ w
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            x @ w
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((y - x @ t).square().sum() / (x @ t).square().sum()),
            model=len(raw),
            opt=len(opt),
            projector=sum(u.numel() * 4 for u in state[3:]),
            sha=hashlib.sha256(raw).hexdigest(),
            train_s=train,
            eval_s=statistics.median(ts),
            mac=6144,
            projection_mac_step=0
            if m == "full"
            else 2 * 48 * state[1].numel() + (8 * 48 * 8 * 4 if m == "mirror" else 0),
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
