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


def step(v, w, h, d, ph, p, k, u):
    limit = p[:, 1] * (1 + 0.22 * t.sin(ph + 0.19 * k))
    force = ((w - v) * p[:, 0]).clamp(-limit, limit)
    torque = t.where(d, h[:, -1, 2], u)
    a = v + 0.02 * (force - 0.12 * v)
    b = w + 0.02 * (torque - force) / 0.25
    return a, b, t.cat([h[:, 1:], t.stack([a, b, u], 1)[:, None]], 1)


def drive(h, r, p):
    v, w = h[:, -1, 0], h[:, -1, 1]
    a = (4 * (r - v) + 0.12 * v).clamp(-p[:, 1] * 0.9, p[:, 1] * 0.9)
    return (a + 2 * (a / p[:, 0] - (w - v))).clip(-4, 4)


def sensor(h, r):
    return t.cat([h[:, -1], r[:, None]], 1)


def samples():
    v, w, h, d, ph, r = init(384)
    rows = []
    labels = []
    for k in range(80):
        if k == 40:
            r = -r
        p = train[(t.arange(len(v)) + k // 27) % 6]
        rows.append(sensor(h, r))
        labels.append(drive(h, r, p))
        u = (drive(h, r, mu.expand(len(v), 2)) + t.randn_like(v) * 0.6).clip(-4, 4)
        v, w, h = step(v, w, h, d, ph, p, k, u)
    return t.stack(rows), t.stack(labels)


class Net(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.gru = nn.GRU(4, 12)
        self.head = nn.Linear(12, 1)
        if m in ["view", "film", "gain", "zero"]:
            self.code = nn.Linear(12, 2)
            nn.init.zeros_(self.code.weight)
            nn.init.zeros_(self.code.bias)

    def read(self, h):
        if hasattr(self, "code"):
            q = self.code(h).tanh()
            a = h.unflatten(-1, (2, 6))
            if self.m == "view":
                x, y = a[..., ::2], a[..., 1::2]
                c, s = q.cos().unsqueeze(-1), q.sin().unsqueeze(-1)
                h = t.stack([x * c - y * s, x * s + y * c], -1).flatten(-3)
            if self.m == "gain":
                h = (a * (1 + q.unsqueeze(-1))).flatten(-2)
            if self.m == "film":
                h = h * (1 + q[..., :1]) + q[..., 1:]
        return self.head(h).squeeze(-1).clip(-4, 4)


def fit(seed):
    t.manual_seed(seed)
    x, y = samples()
    net = Net("implicit")
    opt = t.optim.Adam(net.parameters(), lr=0.005)
    for _ in range(300):
        j = t.randint(384, (32,))
        h, _ = net.gru(x[:, j])
        loss = (net.read(h) - y[:, j]).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with t.no_grad():
        h = net.gru(x)[0].flatten(0, 1)
    return net, h, y.flatten()


def adapt(seed, m, base, h, y):
    net = Net(m)
    net.load_state_dict(base.state_dict(), strict=False)
    if m == "implicit":
        return net
    opt = t.optim.Adam((net.head if m == "refit" else net.code).parameters(), lr=0.005)
    t.manual_seed(seed + 1)
    for _ in range(150):
        j = t.randint(len(y), (512,))
        loss = (net.read(h[j]) - y[j]).square().mean()
        net.zero_grad()
        loss.backward()
        opt.step()
    return net


def codec(net):
    h = json.dumps(dict(mode=net.m, dt=0.02, hidden=12, limit=4)).encode()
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


def evaluate(seed, net, fresh):
    out, size, digest = codec(net)
    t.manual_seed(seed + 2)
    v, w, h, d, ph, r = init(144)
    state = t.zeros(1, len(v), 12)
    assert all(t.equal(a, b) for a, b in zip(net.parameters(), out.parameters()))
    table = test if fresh else (test + mu) / 2
    lat = 0
    rows = []
    start = clock()
    for k in range(240):
        if k == 120:
            r = -r
        p = table[(t.arange(len(v)) + k // 80) % 3]
        tic = clock()
        _, state = out.gru(sensor(h, r)[None], state)
        u = out.read(state[0])
        lat += clock() - tic
        v, w, h = step(v, w, h, d, ph, p, k, u)
        rows.append(t.stack([(v - r).abs(), ((v - w).abs() > 0.35).float(), w.abs()]))
    wall = clock() - start
    err, slip, speed = t.stack(rows, 2)
    a = hasattr(net, "code")
    return dict(
        seed=seed,
        method=net.m,
        reward=-float(err.mean() + 0.25 * slip.mean()),
        slip=float(slip.mean()),
        failure=float((speed.amax(1) > 5).float().mean()),
        success=float((err[:, -20:].mean(1) < 0.15).float().mean()),
        post_switch=float((err[:, 80:100].mean() + err[:, 160:180].mean()) / 2),
        bytes=size,
        state_bytes=52,
        macs=588 + 24 * a,
        policy_s=lat / 240 / 144,
        sim_s=wall,
        updates=300 + 150 * (net.m != "implicit"),
        train_steps=300 * 32 * 80 + 150 * 512 * (net.m != "implicit"),
        episodes=144,
        steps=240,
        sha256=digest,
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    methods = ["implicit", "refit", "film", "gain", "view", "zero"]
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        start = clock()
        base, h, y = fit(seed)
        pre = clock() - start
        for m in methods:
            start = clock()
            if m == "zero":
                net.m = "zero"
            else:
                net = adapt(seed, m, base, h, y)
            elapsed = clock() - start
            with t.no_grad():
                rows.append(
                    dict(
                        evaluate(seed, net, mode == "fresh"), pre_s=pre, adapt_s=elapsed
                    )
                )
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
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
                    "post_switch",
                    "bytes",
                    "policy_s",
                ]
            ],
        )
