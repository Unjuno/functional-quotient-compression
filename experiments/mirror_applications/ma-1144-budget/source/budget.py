import torch as t, json, csv, sys, hashlib
from pathlib import Path
from statistics import mean
from time import perf_counter as clock

t.set_num_threads(1)
nn = t.nn
worlds = t.tensor([[a, b] for a in (1.0, 2.0, 3.0) for b in (0.3, 1.2, 2.1)])
train = worlds[[1, 2, 3, 5, 6, 7]]
center = t.tensor([2.0, 1.2])
B = t.tensor([[1.0, 1.0], [1.0, -1.0]]) * 0.5


def features(v, r):
    return t.stack([4 * (r - v), t.tanh(5 * v)], 1)


def pretrain():
    v = t.linspace(-2, 2, 1000)
    p = train[t.arange(len(v)) % 6]
    x = features(v, t.sign(t.cos(v * 7)))
    design = t.cat(
        [x, x * ((p - center) @ B)[:, 0:1], x * ((p - center) @ B)[:, 1:]], 1
    )
    return t.linalg.lstsq(design, (x * p).sum(1)).solution.view(3, 2)


def init(n):
    return (
        t.zeros(n),
        t.zeros(n, 8, 2),
        t.randint(2, (n,)).bool(),
        t.rand(n) * 6.28,
        t.randint(2, (n,)) * 2.0 - 1,
    )


def step(v, h, u, p, delay, phase, k):
    force = t.where(delay, h[:, -1, 1] * 10, u)
    dv = (
        0.05
        * (force - p[:, 1] * t.tanh(5 * v) + 0.3 * t.sin(phase + k * 0.12))
        / p[:, 0]
    )
    return v + dv, t.cat([h[:, 1:], t.stack([dv, u / 10], 1)[:, None]], 1)


def obs(v, h):
    return t.cat([v[:, None], h.flatten(1)], 1)


def samples():
    v, h, d, ph, r = init(512)
    p = train[t.arange(512) % 6]
    xs = []
    ps = []
    for k in range(100):
        xs.append(obs(v, h))
        ps.append(p)
        if k % 20 == 0:
            r = -r
        u = ((features(v, r) * center).sum(1) + t.randn(len(v)) * 2).clip(-10, 10)
        v, h = step(v, h, u, p, d, ph, k)
    return t.cat(xs), t.cat(ps)


class Policy(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("actor", t.zeros(3, 2))
        if m == "constant":
            return
        self.enc = nn.Sequential(nn.Linear(17, 16), nn.Tanh())
        self.head = nn.Linear(
            16, 1 if m in ["view", "rank", "residual"] else 6 if m == "bank" else 2
        )
        if m in ["view", "residual"]:
            self.decode = nn.Linear(1, 2)
        if m == "residual":
            self.extra = nn.Linear(16, 2)
        if m == "bank":
            self.register_buffer("experts", t.zeros_like(train))

    def predict(self, x):
        h = self.enc(x)
        q = self.head(h)
        if self.m in ["view", "residual"]:
            q = self.decode(q)
        if self.m == "residual":
            q = q + self.extra(h)
        return q

    def forward(self, x, r):
        f = features(x[:, 0], r)
        base = self.actor[0]
        m = self.m
        if m == "constant":
            w = base
        else:
            z = self.predict(x)
            if m == "id":
                w = base + z
            elif m == "film":
                w = base * (1 + z)
            elif m == "rank":
                w = base + z * self.actor[1]
            elif m == "bank":
                w = self.experts[z.argmax(1)]
            else:
                w = base + z @ self.actor[1:]
        return (f * w).sum(1).clip(-10, 10)


def fit(seed, m, data, actor):
    t.manual_seed(seed)
    net = Policy(m)
    net.actor.copy_(actor)
    if m == "bank":
        net.experts.copy_(actor[0] + ((train - center) @ B) @ actor[1:])
    if m == "constant":
        return net
    x, p = data
    opt = t.optim.Adam(net.parameters(), lr=0.005)
    t.manual_seed(seed + 1)
    labels = (p - center) @ B
    if m == "id":
        labels = p - center
    if m == "rank":
        labels = labels[:, :1]
    if m == "film":
        labels = (p - center) / center
    if m == "bank":
        labels = t.arange(len(p)) % 512 % 6
    for _ in range(500):
        j = t.randint(len(x), (256,))
        q = net.predict(x[j])
        loss = (
            nn.functional.cross_entropy(q, labels[j])
            if m == "bank"
            else (q - labels[j]).square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def codec(net, period):
    h = json.dumps(
        dict(period=period, method=net.m, history=8, dt=0.05, limit=10)
    ).encode()
    b = h.ljust(128) + b"".join(
        a.numpy().astype("<f4").tobytes() for a in net.state_dict().values()
    )
    out = Policy(json.loads(b[:128])["method"])
    k = 128
    for a in out.state_dict().values():
        a.copy_(
            t.frombuffer(bytearray(b[k : k + 4 * a.numel()]), dtype=t.float32).reshape(
                a.shape
            )
        )
        k += a.numel() * 4
    assert k == len(b)
    return out, len(b), hashlib.sha256(b).hexdigest()


switches = [49, 101, 154, 211]


class Controller:
    def __init__(self, net, period, n):
        self.net = net
        self.period = period
        self.ring = t.zeros(n, 8, 2) if period else None
        self.k = 0
        self.cache = None
        self.updates = 0

    def action(self, v, r):
        net = self.net
        w = net.actor[0]
        if self.period:
            if self.k % self.period == 0:
                h = self.ring.roll(-(self.k % 8), 1)
                z = net.predict(obs(v, h))
                self.updates += 1
                if self.period > 1:
                    self.cache = z
            else:
                z = self.cache
            if net.m == "rank":
                w = w + z * net.actor[1]
            elif net.m == "id":
                w = w + z
            else:
                w = w + z @ net.actor[1:]
        return (features(v, r) * w).sum(1).clip(-10, 10)

    def observe(self, dv, u):
        if self.period:
            self.ring[:, self.k % 8, 0] = dv
            self.ring[:, self.k % 8, 1] = u / 10
        self.k += 1


@t.no_grad()
def evaluate(net, period, seed, fresh):
    t.manual_seed(seed + 2)
    out, size, hsh = codec(net, period)
    assert all(
        t.equal(a, b)
        for a, b in zip(net.state_dict().values(), out.state_dict().values())
    )
    v, h, d, ph, r = init(96)
    table = worlds[::4] if fresh else t.tensor([[1.4, 0.6], [1.8, 1.4], [2.7, 1.8]])
    controller = Controller(out, period, len(v))
    start = clock()
    lat = 0
    rows = []
    for k in range(256):
        if k == 128:
            r = -r
        p = table[(t.arange(len(v)) + sum(k >= s for s in switches)) % 3]
        tic = clock()
        u = controller.action(v, r)
        lat += clock() - tic
        old = v
        v, h = step(v, h, u, p, d, ph, k)
        tic = clock()
        controller.observe(v - old, u)
        lat += clock() - tic
        rows.append(t.stack([(r - v).abs(), v.abs()]))
    elapsed = clock() - start
    e, speed = t.stack(rows, 2)
    recovery = []
    for k in switches:
        hit = (e[:, k : k + 40] < 0.1).unfold(1, 5, 1).all(2)
        recovery.append(t.where(hit.any(1), hit.int().argmax(1), 40))
    dim = 1 if net.m == "rank" else 2
    updates = controller.updates
    return dict(
        seed=seed,
        method=net.m,
        period=period,
        reward=-float(e.mean()),
        recovery=float(t.stack(recovery).float().mean()),
        failure=float((speed.amax(1) > 2.5).float().mean()),
        success=float((e[:, -20:].mean(1) < 0.1).float().mean()),
        bytes=size,
        state_bytes=(64 if period else 0) + (dim * 4 if period > 1 else 0),
        refreshes=updates,
        ring_write_B=2048 if period else 0,
        context_output_B=4 * dim * updates,
        cache_write_B=4 * dim * updates if period > 1 else 0,
        observer_flops=2 * (272 + 16 * dim) * updates,
        policy_s=lat / (96 * 256),
        sim_s=elapsed,
        episodes=96,
        steps=256,
        train_updates=500 if period else 0,
        examples=128000 if period else 0,
        sha256=hsh,
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        t.manual_seed(seed)
        data = samples()
        actor = pretrain()
        for m, periods in [
            ("rma", [1, 2, 4, 8]),
            ("id", [1, 4]),
            ("rank", [4]),
            ("constant", [0]),
        ]:
            start = clock()
            net = fit(seed, m, data, actor)
            elapsed = clock() - start
            for p in periods:
                rows.append(
                    dict(evaluate(net, p, seed, mode == "fresh"), fit_s=elapsed)
                )
    Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    for m, p in sorted({(r["method"], r["period"]) for r in rows}):
        print(
            m,
            p,
            *[
                round(
                    mean(r[k] for r in rows if (r["method"], r["period"]) == (m, p)), 8
                )
                for k in [
                    "reward",
                    "recovery",
                    "failure",
                    "success",
                    "bytes",
                    "policy_s",
                ]
            ],
        )
