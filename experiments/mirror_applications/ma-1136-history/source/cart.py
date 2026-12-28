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


def codec(net):
    h = json.dumps(dict(method=net.m, history=8, dt=0.05, limit=10)).encode()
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


def evaluate(net, seed, fresh):
    t.manual_seed(seed + 2)
    v, h, d, ph, r = init(96)
    table = worlds[::4] if fresh else t.tensor([[1.4, 0.6], [1.8, 1.4], [2.7, 1.8]])
    errors = []
    speeds = []
    lat = 0
    start = clock()
    for k in range(160):
        p = table[(t.arange(96) + int(k >= 80)) % 3]
        tic = clock()
        u = net(obs(v, h), r)
        lat += clock() - tic
        v, h = step(v, h, u, p, d, ph, k)
        errors.append((r - v).abs())
        speeds.append(v.abs())
    wall = clock() - start
    a = t.stack(errors, 1)
    hit = (a[:, 80:] < 0.1).unfold(1, 5, 1).all(2)
    recovery = t.where(hit.any(1), hit.int().argmax(1), 80)
    return dict(
        reward=-float(a.mean()),
        failure=float((t.stack(speeds).amax(0) > 2.5).float().mean()),
        success=float((a[:, -20:].mean(1) < 0.1).float().mean()),
        recovery_s=float(recovery.float().mean()) * 0.05,
        sim_s=wall,
        policy_s=lat / (96 * 160),
        state_bytes=h[0].numpy().nbytes,
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    methods = ["view", "rma", "id", "constant", "rank", "film", "residual", "bank"]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        t.manual_seed(seed)
        data = samples()
        actor = pretrain()
        for m in methods:
            start = clock()
            net = fit(seed, m, data, actor)
            elapsed = clock() - start
            with t.no_grad():
                model, size, h = codec(net)
                assert t.equal(
                    net(data[0][:64], t.ones(64)), model(data[0][:64], t.ones(64))
                )
                macs = sum(
                    a.weight.numel()
                    for a in model.modules()
                    if isinstance(a, nn.Linear)
                )
                rows.append(
                    dict(
                        seed=seed,
                        method=m,
                        **evaluate(model, seed, mode == "fresh"),
                        bytes=size,
                        fit_s=elapsed,
                        adapter_flops=2 * macs,
                        updates=0 if m == "constant" else 500,
                        samples=0 if m == "constant" else 128000,
                        worlds=96,
                        steps=160,
                        sha256=h,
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
                round(mean(r[k] for r in rows if r["method"] == m), 8)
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
