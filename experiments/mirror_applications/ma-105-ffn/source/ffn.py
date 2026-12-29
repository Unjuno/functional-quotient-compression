import json, csv, sys, time, hashlib
from pathlib import Path
import torch as t

t.set_num_threads(1)
side = json.loads(Path("PROTOCOL.json").read_text())["title"]
modes = ["untied", "tied", "lora", "rank4", "gain", "generated", "mirror"]


def init(m):
    base = [t.randn(8, 16) * 8**-0.5, t.randn(16, 8) * 0.25]
    factors = [t.randn(8, 4) * 8**-0.5, t.randn(4, 16) * 0.5, t.zeros(4, 1, 4)]
    r = 4 if m == "rank4" else 1
    return base + {
        "untied": [t.zeros(4, 8, 16)],
        "gain": [t.zeros(4, 1, 16)],
        "mirror": factors,
        "generated": factors + [t.zeros(8, 4)],
    }.get(m, [] if m == "tied" else [t.randn(4, 8, r) * 8**-0.5, t.zeros(4, r, 16)])


def run(m, p, x):
    y = x @ p[0]
    if side == "after":
        y = t.nn.functional.gelu(y)
    if m == "gain":
        y = y * (1 + p[2])
    if m == "untied":
        y = y + x @ p[2]
    if m in ("lora", "rank4"):
        y = y + (x @ p[2]) @ p[3]
    if m in ("mirror", "generated"):
        g = p[4] if m == "mirror" else p[4] + x @ p[5]
        y = y + ((x @ p[2]) * g) @ p[3]
    if side == "before":
        y = t.nn.functional.gelu(y)
    return (y @ p[1]).expand(4, -1, -1), y.expand(4, -1, -1)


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
        q[4].uniform_(-1, 1)
    else:
        q[2].normal_(0, 8**-0.5)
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
        p[:2] = q[:2]
        updates = 0 if m == "tied" else 200
        if updates:
            opt = t.optim.Adam([v.requires_grad_() for v in p[2:]], lr=0.03)
        start = time.perf_counter()
        for _ in range(updates):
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
        extra = {}
        if m in ("mirror", "rank4"):
            export = pack(
                m + "_fold",
                [params[0], params[1], params[2], params[3] @ params[1], *params[4:]],
            )

            def folded(p):
                v = x @ p[2]
                if len(p) == 5:
                    v = v * p[4]
                return t.nn.functional.gelu(x @ p[0]) @ p[1] + v @ p[3]

            _, fp = unpack(export)
            fy = folded(fp)
            t.testing.assert_close(fy, y, atol=1e-5, rtol=1e-5)
            start = time.perf_counter()
            for _ in range(40):
                folded(fp)
            extra = dict(
                seconds=(time.perf_counter() - start) / 40,
                model=len(export),
                error=float((fy - y).abs().max()),
            )
        yield dict(
            folded=json.dumps(extra),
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
            updates=updates,
            macs=256
            + dict(lora=24, generated=128, rank4=96, mirror=96, untied=128).get(m, 0),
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
