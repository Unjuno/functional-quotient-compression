import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)
mask = t.ones(4, 4, dtype=t.bool).triu(1)


def backbone(x, weights, i, e):
    w, a, b = weights
    q, k, v = (x @ w).chunk(3, -1)
    z = x + (q @ k.mT / 8**0.5).masked_fill(mask, -t.inf).softmax(-1) @ v
    h = 4 * (i + 1)
    return (z @ a[e, :, :h]).relu() @ b[e, :h]


def apply(x, z, gain=False):
    if gain:
        return x * (1 + z[:, None, None, :])
    u, v = x.reshape(*x.shape[:-1], 4, 2).unbind(-1)
    c, s = z.cos()[:, None, None, :], z.sin()[:, None, None, :]
    return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)


axes = ["width", "expert", "time"]


def roles(m):
    return [i for i, name in enumerate(axes) if name != m]


def codes(m, p, ids):
    if m == "common":
        return p.expand(len(ids), 4)
    if m == "lookup":
        return p[ids[:, 0] * 16 + ids[:, 1] * 4 + ids[:, 2]]
    return sum(p[j, ids[:, i]] for j, i in enumerate(roles(m)))


def pack(m, w, p):
    return json.dumps([m, list(p.shape), 8, 4, 16]).encode().ljust(128) + b"".join(
        a.detach().numpy().tobytes() for a in [*w, p]
    )


def load(b):
    m, s, *_ = json.loads(b[:128])
    a = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    return (
        m,
        [
            a[:192].reshape(8, 24),
            a[192:704].reshape(4, 8, 16),
            a[704:1216].reshape(4, 16, 8),
        ],
        a[1216:].reshape(s),
    )


def run(seed, kind, axis=None):
    t.manual_seed(seed)
    w = [t.randn(8, 24) / 8**0.5, t.randn(4, 8, 16) / 8**0.5, t.randn(4, 16, 8) / 4]
    ids = t.cartesian_prod(*[t.arange(4)] * 3)
    if axis is not None:
        ids = t.zeros(4, 3, dtype=t.long)
        ids[:, axis] = t.arange(4)
    angles = 1.3 * t.rand(3, 4, 4) - 0.65
    z = angles[axis] if axis is not None else codes("mirror", angles, ids)
    if kind == "stress":
        z = 1.3 * t.rand(64, 4) - 0.65
    data = t.randn(192, 4, 8)
    features = t.stack([backbone(data, w, i, e) for i, e, _ in ids.tolist()])
    y = apply(features, z)
    train = ids.sum(1) % 4 != 0 if axis is None else t.ones(4, dtype=t.bool)
    audit = ~train if axis is None else train
    x, target = features[train, :64], y[train, :64]
    for m in (
        ["common", "mirror"]
        if axis is not None
        else ["common", "lookup", "gain", *axes, "mirror"]
    ):
        shape = {"common": (1, 4), "lookup": (64, 4)}.get(
            m, (len(roles(m)), 4, 8 if m == "gain" else 4)
        )
        if axis is not None and m == "mirror":
            shape = (4, 4)
        p = t.zeros(shape, requires_grad=True)

        def get(p, j):
            return (
                p[j[:, axis]] if axis is not None and m == "mirror" else codes(m, p, j)
            )

        opt = t.optim.Adam([p], lr=0.05)
        start = time.perf_counter()
        for _ in range(120):
            opt.zero_grad()
            (
                apply(x, get(p, ids[train]), m == "gain") - target
            ).square().mean().backward()
            opt.step()
        elapsed = time.perf_counter() - start
        with t.no_grad():
            b = pack(m, w, p)
            _, weights, r = load(b)
            assert all(t.equal(u, v) for u, v in zip(w + [p], weights + [r]))
            out = apply(features[:, 64:], get(r, ids), m == "gain")

            def loss(j):
                a = y[j, 64:]
                return float((out[j] - a).square().sum() / a.square().sum())

            times = []
            for i in range(4):
                j = t.tensor([[i, 0, 0]])
                ts = []
                for _ in range(24):
                    start = time.perf_counter()
                    apply(
                        backbone(data[64:], weights, i, 0)[None], get(r, j), m == "gain"
                    )
                    ts.append(time.perf_counter() - start)
                times.append(statistics.median(ts[3:]))
            yield dict(
                seed=seed,
                kind=kind,
                axis=axis,
                mode=m,
                error=loss(audit),
                seen=loss(train),
                model=len(b),
                sha=hashlib.sha256(b).hexdigest(),
                updates=120,
                train_s=elapsed,
                eval_s=statistics.mean(times),
                by_width=times,
                tokens=512,
                mac_per_token=[256 + 64 * h for h in range(1, 5)],
            )


def gate():
    rows = [
        r
        for i in range(3)
        for seed in range(400101, 400104)
        for r in run(seed, "aligned", i)
    ]
    Path("runs/gate.json").write_text(json.dumps(rows, indent=2))
    for i in range(3):
        a, b = [
            statistics.mean(
                r["error"] for r in rows if r["axis"] == i and r["mode"] == m
            )
            for m in ["common", "mirror"]
        ]
        print(i, a, b)
        assert b < 0.01 and a - b >= 0.02


if __name__ == "__main__" and sys.argv[1] == "gate":
    gate()
    sys.exit()
if __name__ == "__main__":
    stage = sys.argv[1]
    assert Path("runs/gate.json").exists()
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
