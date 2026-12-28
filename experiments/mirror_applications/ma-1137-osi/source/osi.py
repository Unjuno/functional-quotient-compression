from pathlib import Path
from statistics import mean
from time import perf_counter as clock
import torch as t, json, sys, csv, hashlib

t.set_num_threads(1)
nn = t.nn
grid = t.cartesian_prod(*[t.arange(3)] * 3).float() - 1
mask = grid.sum(1) % 3 == 0
train, test = grid[~mask], grid[mask]


def physics(z):
    return z * z.new_tensor([1, 1, 0.9]) + z.new_tensor([2, 2, 1.2])


def init(n):
    return (
        t.zeros(n, 2),
        t.zeros(n, 8, 4),
        t.randint(2, (n, 1)).bool(),
        t.rand(n, 2) * 6.28,
        t.randint(2, (n, 2)) * 2.0 - 1,
    )


def step(v, h, d, phase, k, z, u):
    p = physics(z)
    f = t.where(d, h[:, -1, 2:] * 10, u)
    dv = (
        0.05 * (f - p[:, 2:] * t.tanh(5 * v) + 0.3 * t.sin(phase + 0.12 * k)) / p[:, :2]
    )
    return v + dv, t.cat([h[:, 1:], t.cat([dv, u / 10], 1)[:, None]], 1)


def obs(v, h):
    return t.cat([v, h.flatten(1)], 1)


def force(v, r, z):
    p = physics(z)
    return ((r - v) * 4 * p[:, :2] + p[:, 2:] * t.tanh(5 * v)).clip(-10, 10)


def fit(seed):
    t.manual_seed(seed)
    v, h, d, phase, r = init(540)
    z = train[t.arange(len(v)) % 18]
    xs = []
    for k in range(100):
        xs.append(obs(v, h))
        if k % 20 == 0:
            r = -r
        u = (force(v, r, t.zeros_like(z)) + t.randn_like(v) * 2).clip(-10, 10)
        v, h = step(v, h, d, phase, k, z, u)
    x = t.cat(xs)
    actor = nn.Sequential(nn.Linear(7, 16), nn.Tanh(), nn.Linear(16, 2))
    enc = nn.Sequential(nn.Linear(34, 24), nn.Tanh(), nn.Linear(24, 3))
    opt = t.optim.Adam([*actor.parameters(), *enc.parameters()], lr=0.005)
    for _ in range(800):
        i = t.randint(len(x), (256,))
        a = z[i % 540]
        v = t.rand(256, 2) * 4 - 2
        r = t.randint(2, (256, 2)) * 2.0 - 1
        loss = (enc(x[i]) - a).square().mean() + (
            actor(t.cat([v, r, a], 1)) - force(v, r, a) / 10
        ).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [q.detach() for q in [*actor.parameters(), *enc.parameters()]]


def compress(m, weights):
    w, *rest = weights
    c = w[:, 4:]
    if m == "constant":
        parts = []
    elif m.startswith("rank"):
        k = int(m[-1])
        u, s, v = t.linalg.svd(c, full_matrices=False)
        parts = [u[:, :k] * s[:k], v[:k]]
    elif m == "sparse":
        idx = c.flatten().abs().topk(24).indices
        parts = [idx.byte(), c.flatten()[idx]]
    else:
        parts = [c]
    if m == "constant":
        rest = rest[:3]
    return [w[:, :4], *rest, *parts]


def codec(m, weights):
    xs = compress(m, weights)
    h = json.dumps([m, [(list(x.shape), x.element_size()) for x in xs]]).encode()
    assert len(h) < 256
    b = h.ljust(256) + b"".join(x.numpy().tobytes() for x in xs)
    op, shapes = json.loads(b[:256])
    out = []
    i = 256
    for s, k in shapes:
        j = i + k * t.Size(s).numel()
        out.append(
            t.frombuffer(
                bytearray(b[i:j]), dtype=t.uint8 if k == 1 else t.float32
            ).reshape(s)
        )
        i = j
    assert i == len(b) and all(t.equal(a, b) for a, b in zip(xs, out))
    if op == "sparse":
        idx, val = out[-2:]
        out = out[:-2] + [t.zeros(48).scatter_(0, idx.long(), val).reshape(16, 3)]
    return out, len(b), hashlib.sha256(b).hexdigest()


def estimate(xs, v, h):
    a, b, c, d = xs[4:8]
    return ((obs(v, h) @ a.T + b).tanh() @ c.T + d).clip(-1, 1)


def act(xs, v, r, z):
    a, b, c, d = xs[:4]
    y = t.cat([v, r], 1) @ a.T + b
    if len(xs) == 10:
        y += (z @ xs[9].T) @ xs[8].T
    elif len(xs) == 9:
        y += z @ xs[8].T
    return ((y.tanh() @ c.T + d) * 10).clip(-10, 10)


def evaluate(seed, m, weights, fresh, oracle=False):
    t.manual_seed(seed + 1)
    xs, size, digest = codec(m, weights)
    v, h, d, ph, r = init(144)
    table = test if fresh else test * 0.65
    errors = []
    speeds = []
    diff = []
    lat = 0
    start = clock()
    for k in range(160):
        z = table[(t.arange(len(v)) + int(k >= 80)) % 9]
        tic = clock()
        q = (
            z
            if oracle
            else (v.new_zeros((len(v), 3)) if m == "constant" else estimate(xs, v, h))
        )
        u = act(xs, v, r, q)
        lat += clock() - tic
        diff.append((physics(q) - physics(z)).abs().mean(0))
        v, h = step(v, h, d, ph, k, z, u)
        errors.append((v - r).abs().mean(1))
        speeds.append(v.abs().amax(1))
    wall = clock() - start
    e = t.stack(errors, 1)
    good = (e[:, 80:] < 0.1).unfold(1, 5, 1).all(2)
    recovery = t.where(good.any(1), good.int().argmax(1), 80).float().mean()
    a, b, c = t.stack(diff).mean(0).tolist()
    return dict(
        seed=seed,
        method=m,
        oracle=oracle,
        reward=-float(e.mean()),
        failure=float((t.stack(speeds).amax(0) > 2.5).float().mean()),
        success=float((e[:, -20:].mean(1) < 0.1).float().mean()),
        recovery_s=0.05 * float(recovery),
        mass_mae=a,
        inertia_mae=b,
        friction_mae=c,
        bytes=size,
        history_bytes=0 if m == "constant" or oracle else 128,
        sim_s=wall,
        policy_s=lat / 160 / 144,
        macs=(0 if oracle or m == "constant" else 888)
        + 96
        + dict(rank1=19, rank2=38, constant=0).get(m, 48),
        updates=800,
        samples=204800,
        episodes=144,
        steps=160,
        sha256=digest,
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        start = clock()
        w = fit(seed)
        fit_s = clock() - start
        for op in [False, True]:
            for m in (
                ["dense", "rank2"]
                if op
                else ["dense", "rank2", "rank1", "constant", "sparse"]
            ):
                rows.append(
                    dict(evaluate(seed, m, w, mode == "fresh", op), fit_s=fit_s)
                )
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m, op in sorted({(r["method"], r["oracle"]) for r in rows}):
        print(
            m,
            op,
            *[
                round(
                    mean(r[k] for r in rows if r["method"] == m and r["oracle"] == op),
                    7,
                )
                for k in [
                    "reward",
                    "failure",
                    "success",
                    "recovery_s",
                    "bytes",
                    "policy_s",
                ]
            ],
        )
