import json, csv, sys, time, hashlib
from pathlib import Path
import torch as t

t.set_num_threads(1)
side = json.loads(Path("PROTOCOL.json").read_text())["title"]
up = True
d, h = (8, 16) if up else (16, 8)
modes = ["untied", "tied", "lora", "generated", "gain", "pair", "free", "mirror"]


def init(m):
    w = t.randn(4, d, h) * d**-0.5
    fixed = t.randn(h, d) * h**-0.5
    return [w if m == "untied" else w[:1].clone(), fixed] + {
        "lora": [t.randn(4, d, 1) * d**-0.5, t.zeros(4, 1, h)],
        "gain": [t.zeros(4, 1, h)],
        "generated": [t.zeros(4, 1, h), t.zeros(d, h)],
        "pair": [t.eye(2).repeat(4, h // 2, 1, 1)],
        "free": [t.zeros(4, 1, 8)],
        "mirror": [
            t.zeros(4, 1, 2),
            t.stack([t.randperm(8)[:2] for _ in range(4)]).int(),
        ],
    }.get(m, [])


def run(m, p, x):
    z = x if up else t.nn.functional.gelu(x @ p[1])
    y = z @ p[0]
    if m == "lora":
        y = y + (z @ p[2]) @ p[3]
    if m == "gain":
        y = y * (1 + p[2])
    if m == "generated":
        y = y * (1 + (z @ p[3] + p[2]).tanh())
    if m == "pair":
        y = t.einsum("bnki,rkij->rnkj", y.reshape(1, -1, h // 2, 2), p[2]).flatten(-2)
    if m in ("mirror", "free"):
        a, b = y[..., ::2], y[..., 1::2]
        angle = p[2]
        if m == "mirror":
            idx = p[3].long()[:, None, :].expand(4, x.size(0), 2)
            a, b = [v.expand(4, -1, -1).gather(-1, idx) for v in (a, b)]
        c, s = angle.cos(), angle.sin()
        base = y
        y = t.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)
        if m == "mirror":
            cols = t.stack([2 * idx, 2 * idx + 1], -1).flatten(-2)
            y = base.expand(4, -1, -1).scatter(-1, cols, y)
    if up:
        z = t.nn.functional.gelu(y)
        y = z @ p[1]
    return y.expand(4, -1, -1), z.expand(4, -1, -1)


def pack(m, p):
    return json.dumps([m, side, [list(a.shape) for a in p]]).encode().ljust(
        128
    ) + b"".join(
        a.detach().numpy().astype("<i4" if a.dtype == t.int32 else "<f4").tobytes()
        for a in p
    )


def unpack(b):
    m, target, sh = json.loads(b[:128])
    assert target == side
    v = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    out = [
        x.reshape(s) for s, x in zip(sh, v.split([int(t.tensor(s).prod()) for s in sh]))
    ]

    if m == "mirror":
        out[-1] = out[-1].view(t.int32)
    return m, out


def world(seed, kind):
    t.manual_seed(seed)
    teacher = "mirror" if kind == "aligned" else "free"
    q = init(teacher)
    if teacher in ("mirror", "free"):
        q[2].uniform_(-1, 1)
    support = q[3] if teacher == "mirror" else init("mirror")[3]
    t.manual_seed(seed + 100000)
    train = t.randn(128, 8)
    goal = run(teacher, q, train)[0]
    x = t.randn(512, 8)
    target = run(teacher, q, x)[0].double()
    loss = lambda z: float(
        -(target.softmax(-1) * z.double().log_softmax(-1)).sum(-1).mean()
    )
    for m in modes:
        t.manual_seed(seed + 900000)
        p = init(m)
        p[1] = q[1]
        if m == "mirror":
            p[3] = support
        opt = t.optim.Adam(
            [
                v.requires_grad_()
                for j, v in enumerate(p)
                if j != 1 and v.is_floating_point()
            ],
            lr=0.03,
        )
        start = time.perf_counter()
        for _ in range(200):
            opt.zero_grad()
            mse = (run(m, p, train)[0] - goal).square().mean()
            mse.backward()
            opt.step()
        wall = time.perf_counter() - start
        blob = pack(m, p)
        name, params = unpack(blob)
        y, z = run(name, params, x)
        assert t.equal(y, run(m, p, x)[0].detach())
        start = time.perf_counter()
        for _ in range(40):
            run(name, params, x)
        elapsed = (time.perf_counter() - start) / 40
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=loss(y),
            excess=loss(y) - loss(target),
            hidden_var=float(z.var(0).mean()),
            output_var=float(y.var(0).mean()),
            model=len(blob),
            train_s=wall,
            eval_s=elapsed,
            updates=200,
            macs=256
            + dict(free=2 * h, mirror=8, pair=2 * h, lora=d + h, generated=d * h).get(
                m, 0
            ),
            sha=hashlib.sha256(blob).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for seed in json.load(open("PROTOCOL.json"))[stage]["worlds_or_seeds"]
        for k in ("aligned", "private")
        for r in world(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r["kind"], r["mode"], r["excess"], r["model"])
