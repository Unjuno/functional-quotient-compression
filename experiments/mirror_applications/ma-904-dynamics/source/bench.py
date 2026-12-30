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


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


import mujoco as mj

i, j = torch.cartesian_prod(torch.arange(12), torch.arange(24)).T
seen = (i + j) % 4 != 0


def simulate(mass, f, wall, mask):
    out = []
    for k in range(12):
        barrier = '<geom type="box" size=".02 5 2" pos=".57 0 1"/>' if wall else ""
        model = mj.MjModel.from_xml_string(
            f'<mujoco><option timestep=".01"/><default><geom friction="0 0 0" condim="1"/></default><worldbody><geom type="plane" size="5 5 .1"/>{barrier}<body pos="0 0 .5"><freejoint/><geom type="sphere" size=".1" mass="{float(mass[k])}"/></body></worldbody></mujoco>'
        )
        data = mj.MjData(model)
        for a in j[mask & (i == k)]:
            mj.mj_resetData(model, data)
            data.qvel[:2] = (f[a] / mass[k]).numpy()
            seq = []
            for _ in range(80):
                mj.mj_step(model, data)
                seq.append([*data.qpos[:3], float(data.ncon > 0)])
            out.append(seq)
    return torch.tensor(out, dtype=torch.float32)


def pred(m, p):
    f = p[0]
    u, v = i[~seen], j[~seen]
    if m == "physics":
        return simulate(p[1], f, p[2].item(), ~seen)
    if m == "mirror":
        xy = f[v] * p[1][u, None]
        return torch.cat(
            [xy[:, None] * p[2][None, :, None], p[3].expand(len(u), -1, -1)], 2
        )
    if m == "action":
        return p[1][v]
    if m == "embedding":
        return p[1][u] + p[1][12 + v]
    if m == "independent":
        dist = torch.cdist(f[v], f).masked_fill(~seen.view(12, 24)[u], float("inf"))
        idx = seen.long().cumsum(0)[24 * u + dist.argmin(1)] - 1
        return p[1][idx]
    return (torch.cat([f[v], torch.ones(len(v), 1)], 1)[:, None] @ p[1][u]).view(
        -1, 80, 4
    )


def run(seed, kind):
    torch.manual_seed(seed)
    mass = 0.5 + 1.5 * torch.rand(12)
    f = torch.nn.functional.normalize(rand(24, 2), dim=1) * (
        0.4 + 1.6 * torch.rand(24, 1)
    )
    wall = torch.tensor(float(kind == "stress"))
    t = simulate(mass, f, wall.item(), torch.ones_like(seen))
    y = t[seen]
    a = f[j[seen]]
    g = ((a * y[:, 0, :2]).sum(1) / a.square().sum(1) / 0.01).view(12, -1).mean(1)
    vel = a * g[i[seen], None]
    curve = (vel[:, None] * y[:, :, :2]).sum((0, 2)) / vel.square().sum()
    x = torch.cat([torch.eye(12)[i], torch.eye(24)[j]], 1)[seen]
    b = torch.cat([a, torch.ones(len(a), 1)], 1).view(12, -1, 3)
    for m, q in dict(
        mirror=[g, curve, y[:, :, 2:].mean(0)],
        physics=[mass, wall],
        independent=[y],
        action=[torch.stack([t[seen & (j == k)].mean(0) for k in range(24)])],
        embedding=[(torch.linalg.pinv(x) @ y.flatten(1)).view(-1, 80, 4)],
        bilinear=[torch.linalg.pinv(b) @ y.reshape(12, -1, 320)],
    ).items():
        raw = pack(f, *q)
        p = load(raw)
        z, e = timed(lambda: pred(m, p))
        h = t[~seen]
        c = z[:, :, 3] >= 0.5
        r = h[:, :, 3].bool()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((z[:, :, :3] - h[:, :, :3]).square().sum(2).mean().sqrt()),
            last=float((z[:, -1, :3] - h[:, -1, :3]).norm(dim=1).mean()),
            f1=float(2 * (c & r).sum() / (c.sum() + r.sum())),
            model=len(raw),
            eval_s=e,
            sha=hashlib.sha256(raw).hexdigest(),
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
