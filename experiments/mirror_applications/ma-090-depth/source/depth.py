import json, csv, sys, time, hashlib
from pathlib import Path
import torch as t

t.set_num_threads(1)
modes = ["untied", "tied", "lora", "generated", "gain", "free", "add", "mirror"]


def init(m):
    w = t.randn(8, 16, 16) * 0.25
    return [w if m == "untied" else w[:2].clone()] + {
        "untied": [],
        "tied": [],
        "lora": [t.randn(8, 16, 1) * 0.25, t.zeros(8, 1, 16)],
        "generated": [t.zeros(8, 1, 16), t.zeros(16, 16)],
        "gain": [t.zeros(8, 1, 16)],
        "free": [t.zeros(8, 8)],
        "add": [t.zeros(2, 8), t.zeros(4, 8)],
        "mirror": [t.ones(2, 8), t.zeros(4, 8)],
    }[m]


def apply(m, p, x, i):
    w = p[0][i if m == "untied" else i % 2]

    def rotate(x, a):
        u, v = x[..., ::2], x[..., 1::2]
        c, s = a.cos().unsqueeze(-2), a.sin().unsqueeze(-2)
        return t.stack([u * c - v * s, u * s + v * c], -1).flatten(-2)

    if m in ("mirror", "add", "free"):
        if m == "free":
            a = p[1][i]
        elif m == "add":
            a = p[1][i % 2] + p[2][i // 2]
        else:
            a = p[1][i % 2] * p[2][i // 2]
        h = rotate(rotate(x, a) @ w, -a)
    else:
        h = x @ w
    if m == "lora":
        h = h + (x @ p[1][i]) @ p[2][i]
    if m == "gain":
        h = h * (1 + p[1][i])
    if m == "generated":
        h = h * (1 + (x @ p[2] + p[1][i]).tanh())
    return x + 0.4 * h.tanh()


def run(m, p, x):
    seq = [x]
    for j in range(8):
        seq.append(apply(m, p, seq[-1], j))
    return t.stack(seq)


def pack(m, p):
    return json.dumps([m, [list(a.shape) for a in p]]).encode().ljust(128) + b"".join(
        a.detach().numpy().astype("<f4").tobytes() for a in p
    )


def unpack(b):
    m, sh = json.loads(b[:128])
    v = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    return m, [
        x.reshape(s) for s, x in zip(sh, v.split([int(t.tensor(s).prod()) for s in sh]))
    ]


def world(seed, kind):
    t.manual_seed(seed)
    teacher = "mirror" if kind == "aligned" else "free"
    params = init(teacher)
    for a in params[1:]:
        a.uniform_(-1, 1)
    train = run(teacher, params, t.randn(256, 16))
    x = t.randn(512, 16)
    target = run(teacher, params, x)[-1].double()
    loss = lambda z: float(
        -(target.softmax(-1) * z.double().log_softmax(-1)).sum(-1).mean()
    )
    for m in modes:
        t.manual_seed(seed + 900000)
        p = [a.requires_grad_() for a in init(m)]
        opt = t.optim.Adam(p, lr=0.02)
        start = time.perf_counter()
        for _ in range(300):
            opt.zero_grad()
            mse = (apply(m, p, train[:-1], t.arange(8)) - train[1:]).square().mean()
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
            updates=300,
            macs=8
            * (
                256 + dict(add=64, free=64, mirror=64, lora=32, generated=256).get(m, 0)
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
