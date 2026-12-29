import json, csv, sys, time, hashlib
from pathlib import Path
import torch as t

t.set_num_threads(1)
side = json.loads(Path("PROTOCOL.json").read_text())["title"]
mask = t.ones(6, 6, dtype=t.bool).triu(1)
modes = ["untied", "tied", "lora", "generated", "gain", "mirror"]


def init(m):
    w = t.randn(4, 6, 8, 8) * 8**-0.5
    return [w if m == "untied" else w[:1].clone()] + {
        "untied": [],
        "tied": [],
        "lora": [t.randn(6, 4, 8, 1) * 8**-0.5, t.zeros(6, 4, 1, 8)],
        "generated": [t.zeros(6, 4, 1, 8), t.zeros(6, 8, 8)],
        "gain": [t.zeros(6, 4, 1, 8)],
        "mirror": [t.zeros(4, 4)],
    }[m]


def apply(m, p, x, i):
    w = p[0][i if m == "untied" else 0]

    def rotate(x, a):
        u, v = x[..., ::2], x[..., 1::2]
        c, s = a.cos()[..., None, None, :], a.sin()[..., None, None, :]
        return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)

    def proj(z, j):
        f = z.flatten(-3, -2)
        h = f @ w[..., j, :, :]
        if m == "lora":
            h = h + (f @ p[1][j, i]) @ p[2][j, i]
        if m == "gain":
            h = h * (1 + p[1][j, i])
        if m == "generated":
            h = h * (1 + (f @ p[2][j] + p[1][j, i]).tanh())
        return h.reshape_as(z)

    if m == "mirror":
        x = rotate(x, p[1][i])
    logits = proj(x, 0) @ proj(x, 1).transpose(-1, -2) * 8**-0.5
    y = x + 0.4 * proj(logits.masked_fill(mask, -t.inf).softmax(-1) @ proj(x, 2), 3)
    z = y + 0.4 * proj(proj(y, 4).tanh(), 5)
    return rotate(z, -p[1][i]) if m == "mirror" else z


def run(m, p, x):
    seq = [x]
    for j in range(4):
        seq.append(apply(m, p, seq[-1], j))
    return t.stack(seq)


def pack(m, p):
    return json.dumps([m, side, [list(a.shape) for a in p]]).encode().ljust(
        128
    ) + b"".join(a.detach().numpy().astype("<f4").tobytes() for a in p)


def unpack(b):
    m, target, sh = json.loads(b[:128])
    assert target == side
    v = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    return m, [
        x.reshape(s) for s, x in zip(sh, v.split([int(t.tensor(s).prod()) for s in sh]))
    ]


def world(seed, kind):
    t.manual_seed(seed)
    teacher = "mirror" if kind == "aligned" else "untied"
    params = init(teacher)
    if teacher == "mirror":
        params[1].uniform_(-1, 1)
    train = run(teacher, params, t.randn(32, 6, 8))
    x = t.randn(128, 6, 8)
    target = run(teacher, params, x)[-1].double()
    loss = lambda z: float(
        -(target.softmax(-1) * z.double().log_softmax(-1)).sum(-1).mean()
    )
    for m in modes:
        t.manual_seed(seed + 900000)
        p = [a.requires_grad_() for a in init(m)]
        opt = t.optim.Adam(p, lr=0.03)
        start = time.perf_counter()
        for _ in range(200):
            opt.zero_grad()
            mse = (apply(m, p, train[:-1], t.arange(4)) - train[1:]).square().mean()
            mse.backward()
            opt.step()
        wall = time.perf_counter() - start
        blob = pack(m, p)
        name, q = unpack(blob)
        y = run(name, q, x)
        assert t.equal(y, run(m, p, x).detach())
        start = time.perf_counter()
        for _ in range(20):
            run(name, q, x)
        elapsed = (time.perf_counter() - start) / 20
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=loss(y[-1]),
            excess=loss(y[-1]) - loss(target),
            drop_last=loss(y[-2]) - loss(y[-1]),
            model=len(blob),
            train_s=wall,
            eval_s=elapsed,
            updates=200,
            macs=4 * 6 * (480 + dict(mirror=32, lora=96, generated=384).get(m, 0)),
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
