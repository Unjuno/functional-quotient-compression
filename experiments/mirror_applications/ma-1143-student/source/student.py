from pathlib import Path
from statistics import mean
from time import perf_counter as clock
import torch as t, json, sys, csv, hashlib

t.set_num_threads(1)
nn = t.nn
grid = t.cartesian_prod(t.tensor([8.0, 16.0, 24.0]), t.tensor([1.0, 2.0, 3.0]))
test = grid[[1, 5, 6]]
train = grid[[0, 2, 3, 4, 7, 8]]
mu = t.tensor([16.0, 2.0])
scale = t.tensor([8.0, 1.0])


def init(n):
    return (
        t.zeros(n),
        t.zeros(n),
        t.zeros(n, 8, 3),
        t.randint(2, (n,)).bool(),
        6.28 * t.rand(n),
        2.0 * t.randint(2, (n,)) - 1,
    )


def step(v, w, h, d, ph, p, k, u, inertia):
    limit = p[:, 1] * (1 + 0.22 * t.sin(ph + 0.19 * k))
    force = ((w - v) * p[:, 0]).clamp(-limit, limit)
    torque = t.where(d, h[:, -1, 2], u)
    a = v + 0.02 * (force - 0.12 * v)
    b = w + 0.02 * (torque - force) / inertia
    return a, b, t.cat([h[:, 1:], t.stack([a, b, u], 1)[:, None]], 1)


def drive(h, r, p):
    v, w = h[:, -1, 0], h[:, -1, 1]
    a = (4 * (r - v) + 0.12 * v).clamp(-p[:, 1] * 0.9, p[:, 1] * 0.9)
    return (a + 2 * (a / p[:, 0] - (w - v))).clip(-4, 4)


def samples():
    v, w, h, d, ph, r = init(480)
    j = t.arange(480)
    p = train[j % 6]
    inertia = t.where(j % 12 < 6, 0.22, 0.28)
    rows = []
    for k in range(100):
        if k % 25 == 0:
            r = -r
        rows.append((h, r, drive(h, r, p), p))
        u = (drive(h, r, mu.expand(len(v), 2)) + t.randn_like(v) * 1.1).clip(-4, 4)
        v, w, h = step(v, w, h, d, ph, p, k, u, inertia)
    return tuple(map(t.cat, zip(*rows)))


class Net(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("center", mu.clone())
        if m != "fixed":
            self.layers = nn.Sequential(
                nn.Linear(25, 16), nn.Tanh(), nn.Linear(16, 1 if m == "direct" else 2)
            )

    def forward(self, h, r):
        p = self.center.expand(len(h), 2)
        if self.m != "fixed":
            z = self.layers(t.cat([h.flatten(1), r[:, None]], 1))
            if self.m == "direct":
                return z[:, 0].clip(-4, 4), p
            p = p * (1 + 0.5 * z.tanh())
        return drive(h, r, p), p


def fit(seed, m, data):
    t.manual_seed(seed)
    net = Net(m)
    if m == "fixed":
        return net
    opt = t.optim.Adam(net.parameters(), lr=0.005)
    t.manual_seed(seed + 1)
    for _ in range(500):
        j = t.randint(len(data[0]), (256,))
        h, r, y, p = [a[j] for a in data]
        u, q = net(h, r)
        context = ((q - p) / scale).square().mean()
        loss = (
            context
            if m == "context"
            else (u - y).square().mean() + (0.1 * context if m == "view" else 0)
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def codec(net):
    h = json.dumps(
        dict(mode=net.m, dt=0.02, history=8, drive=[4, 0.12, 0.9, 2, 4])
    ).encode()
    b = h.ljust(128) + b"".join(
        x.numpy().astype("<f4").tobytes() for x in net.state_dict().values()
    )
    out = Net(json.loads(b[:128])["mode"])
    i = 128
    for a in out.state_dict().values():
        j = i + a.numel() * 4
        a.copy_(t.frombuffer(bytearray(b[i:j]), dtype=t.float32).reshape(a.shape))
        i = j
    assert i == len(b)
    return out, len(b), hashlib.sha256(b).hexdigest()


@t.no_grad()
def evaluate(seed, net, inertia, fresh):
    if net is None:
        out = None
        size = digest = None
    else:
        out, size, digest = codec(net)
        assert all(
            t.equal(a, b)
            for a, b in zip(net.state_dict().values(), out.state_dict().values())
        )
    t.manual_seed(seed + 2)
    v, w, h, d, ph, r = init(144)
    table = test if fresh else (test + mu) / 2
    lat = 0
    rows = []
    start = clock()
    for k in range(240):
        if k == 120:
            r = -r
        p = table[(t.arange(len(v)) + int(k >= 80)) % 3]
        tic = clock()
        u = drive(h, r, p) if out is None else out(h, r)[0]
        lat += clock() - tic
        v, w, h = step(v, w, h, d, ph, p, k, u, inertia)
        rows.append(t.stack([(v - r).abs(), ((v - w).abs() > 0.35).float(), w.abs()]))
    wall = clock() - start
    err, slip, speed = t.stack(rows, 2)
    mac = (
        0
        if out is None
        else sum(l.weight.numel() for l in out.modules() if isinstance(l, nn.Linear))
    )
    return dict(
        seed=seed,
        inertia=inertia,
        method="teacher" if out is None else out.m,
        privileged=out is None,
        reward=-float(err.mean() + 0.25 * slip.mean()),
        slip=float(slip.mean()),
        failure=float((speed.amax(1) > 5).float().mean()),
        success=float((err[:, -20:].mean(1) < 0.15).float().mean()),
        bytes=size,
        history_bytes=96 if mac else 0,
        macs=mac,
        sim_s=wall,
        policy_s=lat / 34560,
        updates=500 if mac else 0,
        examples=128000 if mac else 0,
        episodes=144,
        steps=240,
        sha256=digest,
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    fresh = mode == "fresh"
    rows = []
    methods = ["teacher", "fixed", "direct", "context", "action", "view"]
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        t.manual_seed(seed)
        data = samples()
        refs = {}
        for m in methods:
            start = clock()
            net = None if m == "teacher" else fit(seed, m, data)
            elapsed = clock() - start
            for inertia in [0.20, 0.30] if fresh else [0.25]:
                row = evaluate(seed, net, inertia, fresh)
                if m == "teacher":
                    refs[inertia] = row["reward"]
                rows.append(
                    dict(row, fit_s=elapsed, teacher_gap=refs[inertia] - row["reward"])
                )
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if fresh:
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m in methods:
        print(
            m,
            *[
                round(mean(r[k] for r in rows if r["method"] == m), 7)
                for k in [
                    "reward",
                    "slip",
                    "failure",
                    "success",
                    "teacher_gap",
                    "policy_s",
                ]
            ],
        )
