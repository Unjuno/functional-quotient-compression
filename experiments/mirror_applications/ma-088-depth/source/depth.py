import json, csv, sys, time, hashlib
from pathlib import Path
import torch as t

t.set_num_threads(1)
modes = ["untied", "tied", "last", "cycle", "lora", "generated", "mirror"]


def init(m, w):
    g = t.ones(6 if m == "untied" else 3, 1, 1)
    return [
        w.repeat(6, 1, 1) if m == "untied" else w.clone(),
        t.ones_like(g) if m == "tied" else g,
    ] + {
        "generated": [t.zeros(2), t.zeros(8, 1)],
        "lora": [t.randn(3, 8, 1) * 8**-0.5, t.zeros(3, 1, 8)],
    }.get(m, [])


def apply(m, p, x, i):
    h = x @ p[0][i if m == "untied" else 0]
    j = (
        i
        if m == "untied"
        else i % 3
        if m == "cycle"
        else (i.clamp(max=2) if t.is_tensor(i) else min(i, 2))
    )
    g = p[1][j]
    if m == "mirror" and isinstance(i, int) and i >= 3:
        g = p[1].mean() + (i - 1) * (p[1][2] - p[1][0]) / 2
    if m == "generated":
        g = g * (
            1
            + p[2][0]
            + p[2][1] * (i[:, None, None] if t.is_tensor(i) else i)
            + x @ p[3]
        )
    if m == "lora":
        h = h + (x @ p[2][j]) @ p[3][j]
    return x + 0.4 * g * h.tanh()


def run(m, p, x):
    seq = [x]
    for i in range(6):
        x = apply(m, p, x, i)
        seq.append(x)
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
    w = t.randn(1, 8, 8) * 8**-0.5
    teacher = init("untied", w)
    teacher[1][:] = (0.3 + 0.25 * t.arange(6)).reshape(6, 1, 1)
    if kind == "private":
        teacher[1][3:] = 1
        teacher[0][3:].normal_(0, 8**-0.5)
    t.manual_seed(seed + 100000)
    full = run("untied", teacher, t.randn(128, 8))
    x = t.randn(512, 8)
    target = run("untied", teacher, x)[-1].double()
    loss = lambda z: float(
        -(target.softmax(-1) * z.double().log_softmax(-1)).sum(-1).mean()
    )
    for m in modes:
        train = full if m == "untied" else full[:4]
        p = init(m, w)
        start = time.perf_counter()
        updates = 0
        if m in ("mirror", "last", "cycle"):
            h = 0.4 * (train[:-1] @ w[0]).tanh()
            p[1] *= (h * train.diff(dim=0)).sum((1, 2), keepdim=True) / h.square().sum(
                (1, 2), keepdim=True
            )
        if m in ("untied", "lora", "generated"):
            ps = p[:1] if m == "untied" else p[2:]
            opt = t.optim.Adam([v.requires_grad_() for v in ps], lr=0.03)
            updates = 120
            for _ in range(updates):
                opt.zero_grad()
                mse = (
                    (apply(m, p, train[:-1], t.arange(len(train) - 1)) - train[1:])
                    .square()
                    .mean()
                )
                mse.backward()
                opt.step()
        wall = time.perf_counter() - start
        blob = pack(m, p)
        name, q = unpack(blob)
        y = run(name, q, x)
        assert t.equal(y, run(m, p, x).detach())
        start = time.perf_counter()
        for _ in range(40):
            run(name, q, x)
        elapsed = (time.perf_counter() - start) / 40
        active = 6
        yield dict(
            seed=seed,
            prefix_max=float((y[3] - run("untied", teacher, x)[3]).abs().max()),
            kind=kind,
            mode=m,
            nll=loss(y[-1]),
            excess=loss(y[-1]) - loss(target),
            drop_last=loss(y[-2]) - loss(y[-1]),
            model=len(blob),
            train_s=wall,
            eval_s=elapsed,
            updates=updates,
            active=active,
            macs=active * (64 + dict(lora=16, generated=8).get(m, 0)),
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
