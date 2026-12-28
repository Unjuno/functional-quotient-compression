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


def samples():
    v, w, h, d, ph, r = init(480)
    p = train[t.arange(480) % 6]
    rows = []
    for k in range(100):
        rows.append(h)
        if k % 25 == 0:
            r = -r
        u = (drive(h, r, mu.expand(len(v), 2)) + t.randn_like(v) * 1.1).clip(-4, 4)
        v, w, h = step(v, w, h, d, ph, p, k, u)
    return t.cat(rows)


class Net(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("mean", mu.clone())
        if m in ["fixed", "feedback"]:
            return
        self.enc = nn.Sequential(nn.Linear(24, 16), nn.Tanh())
        if m in ["joint", "contrast"]:
            self.head = nn.Linear(16, 6)
            self.register_buffer("profiles", train.clone())
        elif m == "view":
            self.contact = nn.Linear(8, 1)
            self.terrain = nn.Linear(8, 1)
        else:
            self.head = nn.Linear(16, 2)

    def latent(self, h):
        y = self.enc(h.flatten(1))
        if self.m == "view":
            return t.cat([self.contact(y[:, :8]), self.terrain(y[:, 8:])], 1), y
        return self.head(y), y

    def forward(self, h, r):
        p = self.mean.expand(len(h), 2)
        if self.m == "feedback":
            v, w = h[:, -1, 0], h[:, -1, 1]
            return (4 * (r - v) - 2 * (w - v)).clip(-4, 4), p
        if self.m != "fixed":
            q, _ = self.latent(h)
            if self.m in ["joint", "contrast"]:
                p = q.softmax(1) @ self.profiles
            else:
                p = self.mean + q.clip(-1, 1) * (self.mean * 0.5)
        return drive(h, r, p), p


def fit(seed, m, x):
    t.manual_seed(seed)
    net = Net(m)
    if m in ["fixed", "feedback"]:
        return net
    proto = nn.Parameter(t.randn(6, 16))
    opt = t.optim.Adam([*net.parameters(), proto], lr=0.005)
    t.manual_seed(seed + 1)
    for _ in range(500):
        j = t.randint(len(x), (256,))
        y = j % 6
        q, h = net.latent(x[j])
        if m in ["joint", "contrast"]:
            loss = nn.functional.cross_entropy(q, y)
            if m == "contrast":
                logits = (
                    nn.functional.normalize(h) @ nn.functional.normalize(proto).T / 0.15
                )
                loss = loss + 0.25 * nn.functional.cross_entropy(logits, y)
        else:
            loss = (q - (train[y] - mu) / scale).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def design(h, r, u, special):
    if special:
        return t.cat([h.flatten(1)[:, 1:], r[:, None], t.ones_like(r[:, None])], 1)
    return t.stack([h[:, -1, 1] - h[:, -1, 0], r - h[:, -1, 0], u, t.ones_like(r)], 1)


def gate(h):
    return (h[:, -1, 1] - h[:, -1, 0]).abs() > 0.25


def calibrate(seed, base):
    t.manual_seed(seed + 3)
    v, w, h, d, ph, r = init(480)
    p = train[t.arange(480) % 6].clone()
    p[:, 1] = 0.6
    rows = []
    for k in range(100):
        if k % 25 == 0:
            r = -r
        j = gate(h)
        rows.append((h[j], r[j], drive(h, r, p)[j]))
        u = (drive(h, r, mu.expand(len(v), 2)) + t.randn_like(v) * 1.1).clip(-4, 4)
        v, w, h = step(v, w, h, d, ph, p, k, u)
    h, r, y = map(t.cat, zip(*rows))
    u = base(h, r)[0]

    def solve(sp):
        x = design(h, r, u, sp).double()
        b = (y if sp else y - u).double()
        return t.linalg.solve(x.T @ x + 0.01 * t.eye(x.shape[1]), x.T @ b).float()

    return solve(False), solve(True), len(y)


class Policy(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        if m != "solo":
            self.net = Net(m if m in ["rma", "contrast"] else "view")
        if m in ["solo", "special", "view", "always"]:
            self.register_buffer("coef", t.zeros(25 if m in ["solo", "special"] else 4))

    def forward(self, h, r):
        m = self.m
        u = self.net(h, r)[0] if m != "solo" else t.zeros_like(r)
        active = gate(h)
        if m in ["base", "rma", "contrast"]:
            return u, active & False
        if m in ["always", "solo"]:
            active = t.ones_like(active)
        a = h[active]
        if m == "brake":
            u[active] -= 2 * (a[:, -1, 1] - a[:, -1, 0])
        else:
            sp = m in ["special", "solo"]
            z = design(a, r[active], u[active], sp) @ self.coef
            u[active] = z if sp else u[active] + z
        return u.clip(-4, 4), active


def codec(net):
    h = json.dumps(
        dict(mode=net.m, dt=0.02, history=8, threshold=0.25, drive=[4, 0.12, 0.9, 2, 4])
    ).encode()
    b = h.ljust(128) + b"".join(
        x.numpy().astype("<f4").tobytes() for x in net.state_dict().values()
    )
    out = Policy(json.loads(b[:128])["mode"])
    i = 128
    for a in out.state_dict().values():
        j = i + a.numel() * 4
        a.copy_(t.frombuffer(bytearray(b[i:j]), dtype=t.float32).reshape(a.shape))
        i = j
    assert i == len(b)
    return out, len(b), hashlib.sha256(b).hexdigest()


def evaluate(net, seed, fresh, stress):
    out, size, digest = codec(net)
    t.manual_seed(seed + 2)
    v, w, h, d, ph, r = init(144)
    assert all(
        t.equal(a, b)
        for a, b in zip(out.state_dict().values(), net.state_dict().values())
    )
    table = test if fresh else (test + mu) / 2
    rows = []
    lat = 0
    start = clock()
    for k in range(200):
        if k == 100:
            r = -r
        p = table[(t.arange(len(v)) + int(k >= 100)) % 3]
        if stress and 65 <= k < 145:
            p[:, 1] = 0.35 if fresh else 0.75
        tic = clock()
        u, j = out(h, r)
        lat += clock() - tic
        v, w, h = step(v, w, h, d, ph, p, k, u)
        rows.append(
            t.stack([(v - r).abs(), ((v - w).abs() > 0.35).float(), w.abs(), j.float()])
        )
    elapsed = clock() - start
    err, slip, speed, active = t.stack(rows, 2)
    rate = float(active.mean())
    return dict(
        seed=seed,
        stress=stress,
        method=net.m,
        reward=-float(err.mean() + 0.25 * slip.mean()),
        success=float((err[:, -20:].mean(1) < 0.15).float().mean()),
        slip=float(slip.mean()),
        failure=float((speed.amax(1) > 5).float().mean()),
        fallback=rate,
        bytes=size,
        private_bytes=net.coef.numel() * 4 if hasattr(net, "coef") else 0,
        state_bytes=96,
        macs=sum(l.weight.numel() for l in net.modules() if isinstance(l, nn.Linear))
        + (12 if net.m == "contrast" else 0)
        + (net.coef.numel() * rate if hasattr(net, "coef") else 0),
        sim_s=elapsed,
        policy_s=lat / 28800,
        episodes=144,
        steps=200,
        sha256=digest,
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    methods = ["base", "view", "brake", "always", "special", "solo", "rma", "contrast"]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        t.manual_seed(seed)
        x = samples()
        nets = {}
        times = {}
        for name in ["view", "rma", "contrast"]:
            start = clock()
            nets[name] = fit(seed, name, x)
            times[name] = clock() - start
        with t.no_grad():
            start = clock()
            a, b, n = calibrate(seed, nets["view"])
            cal = clock() - start
            for m in methods:
                net = Policy(m)
                key = m if m in nets else "view"
                if m != "solo":
                    net.net = nets[key]
                if hasattr(net, "coef"):
                    net.coef.copy_(a if m in ["view", "always"] else b)
                for stress in [False, True]:
                    rows.append(
                        dict(
                            evaluate(net, seed, mode == "fresh", stress),
                            updates=0 if m == "solo" else 500,
                            examples=0 if m == "solo" else 128000,
                            private_examples=n if hasattr(net, "coef") else 0,
                            fit_s=times[key] if m != "solo" else 0,
                            joint_calibration_s=cal if hasattr(net, "coef") else 0,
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
                round(
                    mean(r[k] for r in rows if r["method"] == m and r["stress"] == s), 6
                )
                for s in [False, True]
                for k in ["reward", "success", "slip", "fallback", "bytes"]
            ],
        )
