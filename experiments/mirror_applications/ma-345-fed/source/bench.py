import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def pack(m, parts):
    h = json.dumps([m, 8, 16, 8, [list(p.shape) for p in parts]]).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(
        p.detach().contiguous().numpy().tobytes() for p in parts
    )


def load(b):
    m, _, _, _, shapes = json.loads(b[:128])
    a = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    parts = []
    for s in shapes:
        n = int(t.Size(s).numel())
        parts.append(a[:n].reshape(s))
        a = a[n:]
    assert not a.numel()
    return m, parts


def angles(shift):
    x = (t.arange(8) + shift) * t.pi / 4
    return t.stack([t.ones_like(x), x.cos(), x.sin()], 1)


def fit(m, w):
    if m == "dense":
        return [w]
    if m == "fourier":
        return [t.linalg.pinv(angles(0)) @ w]
    if m == "hyper":
        e = t.nn.Parameter(t.randn(8, 2))
        net = t.nn.Sequential(t.nn.Linear(2, 16), t.nn.Tanh(), t.nn.Linear(16, 128))
        opt = t.optim.Adam([e, *net.parameters()], lr=0.03)
        for _ in range(400):
            opt.zero_grad()
            (net(e) - w).square().mean().backward()
            opt.step()
        return [e.detach(), *[p.detach() for p in net.parameters()]]
    mean = w.mean(0)
    u, s, v = t.linalg.svd(w - mean, full_matrices=False)
    return [u[:, :2] * s[:2], v[:2], mean]


def predict(m, p):
    if m == "fourier":
        return angles(0.5) @ p[0]
    e = p[0]
    z = (e + e.roll(-1, 0)) / 2
    if m == "dense":
        return z
    if m == "hyper":
        _, a, b, c, d = p
        return t.nn.functional.linear(t.nn.functional.linear(z, a, b).tanh(), c, d)
    if m == "nearest":
        z = e
    if m == "mirror":
        z = t.nn.functional.normalize(z) * e.norm(dim=1).mean()
    return z @ p[1] + p[2]


def run(seed, kind):
    t.manual_seed(seed)
    basis = t.randn(3, 128) * 0.2

    def weights(offset):
        return (
            angles(offset) @ basis + t.randn(8, 128) * 0.01
            if kind == "aligned"
            else t.randn(8, 128) * 0.3
        )

    observed = weights(0)
    target = weights(0.5).reshape(8, 16, 8)
    support = t.randn(8, 8, 16)
    query = t.randn(8, 512, 16)
    y = query @ target
    for m in ["nearest", "linear", "dense", "fourier", "hyper", "mirror"]:
        start = time.perf_counter()
        parts = fit(m, observed)
        train = time.perf_counter() - start
        b = pack(m, parts)
        state = load(b)
        assert t.equal(predict(*state), predict(m, parts))
        times = []
        for _ in range(24):
            start = time.perf_counter()
            w = predict(*state).reshape(8, 16, 8)
            out = query @ w
            times.append(time.perf_counter() - start)
        scores = []
        start = time.perf_counter()
        for step in range(6):
            if step in [0, 1, 5]:
                scores.append(float((query @ w - y).square().sum() / y.square().sum()))
            if step < 5:
                w = w - 0.5 * 2 / 64 * (support.mT @ (support @ w - support @ target))
        adapt = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=scores[0],
            one=scores[1],
            five=scores[2],
            model=len(b),
            adapted=len(pack("snapshots", [w])),
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=train,
            adapt_with_probes_s=adapt,
            eval_s=statistics.median(times[3:]),
            examples=4096,
            mac=4096 * 128,
            decode_mac=8 * dict(hyper=2080, dense=0, fourier=384).get(m, 256),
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
