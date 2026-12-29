import json, csv, sys, time, hashlib
from pathlib import Path
import torch as t

t.set_num_threads(1)
side = json.loads(Path("PROTOCOL.json").read_text())["title"]
d, h = 16, 8
modes = ["untied", "tied", "lora", "generated", "gain", "pair", "mirror"]


def init(m):
    w = t.randn(4, d, h) * d**-0.5
    fixed = t.randn(h, d) * h**-0.5
    return [w if m == "untied" else w[:1].clone(), fixed] + {
        "lora": [t.randn(4, d, 1) * d**-0.5, t.zeros(4, 1, h)],
        "gain": [t.zeros(4, 1, d)],
        "generated": [t.zeros(4, 1, d), t.zeros(d, d)],
        "pair": [t.eye(2).repeat(4, d // 2, 1, 1)],
        "mirror": [t.zeros(4, 1, d // 2)],
    }.get(m, [])


def run(m, p, x):
    z = t.nn.functional.gelu(x @ p[1])
    y = z
    if m == "gain":
        y = y * (1 + p[2])
    if m == "generated":
        y = y * (1 + (z @ p[3] + p[2]).tanh())
    if m == "pair":
        y = t.einsum("bnki,rkij->rnkj", y.reshape(1, -1, d // 2, 2), p[2]).flatten(-2)
    if m == "mirror":
        a, b = y[..., ::2], y[..., 1::2]
        c, s = p[2].cos(), p[2].sin()
        y = t.stack([a * c - b * s, a * s + b * c], -1).flatten(-2)
    out = y @ p[0]
    if m == "lora":
        out = out + (z @ p[2]) @ p[3]
    return out.expand(4, -1, -1), y.expand(4, -1, -1)


def fold(p):
    a = p[2].squeeze(1)
    r = t.stack([a.cos(), a.sin(), -a.sin(), a.cos()], -1).reshape(4, 8, 2, 2)
    return [(r @ p[0].reshape(1, 8, 2, 8)).reshape(4, 16, 8), p[1]]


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
    q = init(teacher)
    if teacher == "mirror":
        q[2].uniform_(-1, 1)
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
        opt = t.optim.Adam(
            [v.requires_grad_() for j, v in enumerate(p) if j != 1], lr=0.03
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
        folded = {}
        if m == "mirror":
            fb = pack("untied", fold(params))
            fm, fp = unpack(fb)
            fy = run(fm, fp, x)[0]
            t.testing.assert_close(y, fy, atol=1e-5, rtol=1e-5)
            start = time.perf_counter()
            for _ in range(40):
                run(fm, fp, x)
            folded = dict(
                model=len(fb),
                eval_s=(time.perf_counter() - start) / 40,
                error=float((y - fy).abs().max()),
            )
        yield dict(
            folded=json.dumps(folded),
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
            + dict(mirror=2 * d, pair=2 * d, lora=d + h, generated=d * d).get(m, 0),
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
