from pathlib import Path
import torch as t, numpy as np, mujoco as mj, json, sys, csv, hashlib
from statistics import mean
from time import perf_counter as clock

t.set_num_threads(1)
nn = t.nn


def grid(*pairs):
    return t.cartesian_prod(*map(t.tensor, pairs)).double()


train = grid([0.45, 0.75], [0.7, 1.3], [0.05, 0.25])


def physics(p):
    l, m, d = p.T
    return 9.81 * m * l, m * l * l + 0.01, d


def gains(p):
    g, I, d = physics(p)
    return t.stack([g + 20 * I, 7 * I - d], 1).float()


def step(p, q, v, u):
    g, I, d = physics(p)
    v = v + 0.02 * (g * q.sin() + u - d * v) / I
    return q + 0.02 * v, v


def model(row):
    l, m, d = row.tolist()
    return mj.MjModel.from_xml_string(
        f'<mujoco><option timestep=".02" integrator="RK4"/><worldbody><body><joint type="hinge" axis="0 1 0" damping="{d}"/><inertial pos="0 0 {l}" mass="{m}" diaginertia=".01 .01 .01"/></body></worldbody></mujoco>'
    )


def samples():
    p = train.repeat(512, 1)
    q = t.rand(len(p), dtype=t.double) * 0.6 - 0.3
    v = t.randn_like(q)
    a = []
    for _ in range(8):
        u = (-13 * q - 3 * v + t.randn_like(q) * 3).clip(-15, 15)
        q, v = step(p, q, v, u)
        a.append(t.stack([q, v, u / 10], 1))
    return t.stack(a, 1).float(), t.arange(len(p)) % 8


class Net(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m
        self.register_buffer("base", gains(train).mean(0))
        if m == "fixed":
            return
        self.enc = (
            nn.GRU(3, 8, batch_first=True)
            if m == "gru"
            else nn.Sequential(nn.Linear(24, 12), nn.Tanh())
        )
        self.head = nn.Linear(
            8 if m == "gru" else 12, dict(id=3, view=1, contrast=8).get(m, 2)
        )
        if m == "view":
            self.decode = nn.Linear(1, 2)
        if m == "contrast":
            self.register_buffer("bank", gains(train))

    def latent(self, h):
        f = self.enc(h)[0][:, -1] if self.m == "gru" else self.enc(h.flatten(1))
        return self.head(f), f

    def forward(self, h):
        if self.m == "fixed":
            return self.base.expand(len(h), 2)
        z, _ = self.latent(h)
        if self.m == "id":
            p = z * z.new_tensor([0.15, 0.3, 0.1]) + z.new_tensor([0.6, 1.0, 0.15])
            return gains(p)
        if self.m == "contrast":
            return z.softmax(1) @ self.bank
        if self.m == "view":
            z = self.decode(z)
        return self.base + z * self.base


def fit(seed, m, data):
    t.manual_seed(seed)
    net = Net(m)
    if m == "fixed":
        return net
    h, y = data
    proto = nn.Parameter(t.randn(8, 12))
    opt = t.optim.Adam([*net.parameters(), proto], lr=0.005)
    t.manual_seed(seed + 1)
    for _ in range(400):
        i = t.randint(len(h), (128,))
        j = y[i]
        if m == "contrast":
            z, f = net.latent(h[i])
            loss = nn.functional.cross_entropy(
                z, j
            ) + 0.25 * nn.functional.cross_entropy(
                nn.functional.normalize(f) @ nn.functional.normalize(proto).T / 0.15, j
            )
        elif m == "id":
            loss = (
                (
                    net.latent(h[i])[0]
                    - t.sign(train[j].float() - t.tensor([0.6, 1.0, 0.15]))
                )
                .square()
                .mean()
            )
        else:
            loss = ((net(h[i]) - gains(train)[j]) / net.base).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net


def codec(net):
    h = json.dumps(dict(mode=net.m, dt=0.02, history=8, limit=15)).encode()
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
def evaluate(seed, net, engine, fresh):
    out, size, digest = codec(net)
    assert all(
        t.equal(a, b)
        for a, b in zip(net.state_dict().values(), out.state_dict().values())
    )
    p = (
        grid([0.35, 0.9], [0.55, 1.5], [0.02, 0.35])
        if fresh
        else grid([0.5, 0.7], [0.8, 1.2], [0.08, 0.22])
    ).repeat(6, 1)
    t.manual_seed(seed + 2)
    q = t.rand(48, dtype=t.double) * 0.6 - 0.3
    v = t.randn_like(q) * 0.15
    h = t.zeros(48, 8, 3)
    h[:, -1, :2] = t.stack([q, v], 1)
    impulse = t.randn(150, 48, dtype=t.double) * 8
    gain = t.rand(48, dtype=t.double) * 0.25 + 0.65
    if engine == "mj":
        mods = [model(r) for r in p[:8]]
        ds = [mj.MjData(mods[i % 8]) for i in range(48)]
        for i, d in enumerate(ds):
            d.qpos[0] = q[i]
            d.qvel[0] = v[i]
    lat = 0
    start = clock()
    failed = t.zeros(48, dtype=t.bool)
    returns = []
    for k in range(150):
        tic = clock()
        u = (-(out(h) * h[:, -1, :2]).sum(1)).clip(-15, 15)
        lat += clock() - tic
        torque = u.double() * (gain if k >= 75 else 1) + (
            impulse[k] if k in [30, 90, 120] else 0
        )
        if engine == "mj":
            forces = torque.numpy()
            for i, d in enumerate(ds):
                d.qfrc_applied[0] = forces[i]
                mj.mj_step(mods[i % 8], d)
            q = t.tensor([d.qpos[0] for d in ds], dtype=t.double)
            v = t.tensor([d.qvel[0] for d in ds], dtype=t.double)
        else:
            q, v = step(p, q, v, torque)
        h = t.cat([h[:, 1:], t.stack([q, v, u / 10], 1).float()[:, None]], 1)
        failed |= q.abs() > 0.8
        returns.append((-4 * q.square() - 0.1 * v.square()).exp() * (~failed))
    wall = clock() - start
    m = net.m
    return dict(
        seed=seed,
        engine=engine,
        method=m,
        reward=float(t.stack(returns).mean()),
        falls=float(failed.float().mean()),
        bytes=size,
        history_bytes=0 if m == "fixed" else 96,
        policy_s=lat / 7200,
        sim_s=wall,
        macs=dict(view=302, latent=312, id=324, contrast=400, gru=2128, fixed=0)[m] + 2,
        updates=400 if m != "fixed" else 0,
        examples=51200 if m != "fixed" else 0,
        episodes=48,
        steps=150,
        sha256=digest,
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    methods = ["fixed", "id", "latent", "contrast", "gru", "view"]
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        t.manual_seed(seed)
        data = samples()
        for m in methods:
            start = clock()
            net = fit(seed, m, data)
            elapsed = clock() - start
            for engine in ["mj", "euler"]:
                rows.append(
                    dict(evaluate(seed, net, engine, mode == "fresh"), fit_s=elapsed)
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
                    mean(r[k] for r in rows if r["method"] == m and r["engine"] == eng),
                    7,
                )
                for eng in ["mj", "euler"]
                for k in ["reward", "falls", "bytes", "policy_s"]
            ],
        )
