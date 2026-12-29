import json, csv, sys, time, hashlib
from pathlib import Path
import torch as t

t.set_num_threads(1)
modes = ["full", "tied", "merged", "untied", "lora", "generated", "mirror"]


def init(m, w, g):
    if m == "full":
        return [w, g]
    a = w[::2].clone() if len(w) > 1 else w.clone()
    if m == "untied" and len(a) == 1:
        a = a.repeat(3, 1, 1)
    b = g.reshape(3, 2, 1, 1).sum(1)
    if m == "tied":
        b = t.ones_like(b)
    return [a, b] + {
        "generated": [t.zeros(8, 1)],
        "lora": [t.randn(3, 8, 1) * 8**-0.5, t.zeros(3, 1, 8)],
    }.get(m, [])


def apply(m, p, x, i):
    h = x @ p[0][i if len(p[0]) > 1 else 0]
    g = p[1][i]
    if m == "generated":
        g = g + x @ p[2]
    if m == "lora":
        h = h + (x @ p[2][i]) @ p[3][i]
    return x + 0.4 * g * h.tanh()


def run(m, p, x):
    seq = [x]
    for i in range(len(p[1])):
        seq.append(apply(m, p, seq[-1], i))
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
    g = t.rand(6, 1, 1) * 0.75 + 0.25
    w = t.randn(1 if kind == "aligned" else 6, 8, 8) * 8**-0.5
    teacher = init("full", w, g)
    train = run("full", teacher, t.randn(128, 8))[::2]
    x = t.randn(512, 8)
    target = run("full", teacher, x)[-1].double()
    loss = lambda z: float(
        -(target.softmax(-1) * z.double().log_softmax(-1)).sum(-1).mean()
    )
    for m in modes:
        p = init(m, w, g)
        start = time.perf_counter()
        updates = 0
        if m in ("untied", "lora", "generated", "mirror"):
            ps = p[:1] if m == "untied" else p[2:] if m == "lora" else p[1:]
            opt = t.optim.Adam([v.requires_grad_() for v in ps], lr=0.03)
            updates = 120
            for _ in range(updates):
                opt.zero_grad()
                mse = (apply(m, p, train[:-1], t.arange(3)) - train[1:]).square().mean()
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
        active = len(q[1])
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
