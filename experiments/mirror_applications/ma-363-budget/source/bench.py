import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def block(x, a, b):
    return (x @ a).relu() @ b


def select(s):
    return t.zeros_like(s, dtype=t.bool).scatter_(
        -1, s.topk(s.size(-1) // 2).indices, True
    )


def forward(x, m, a, b, r, c):
    s = x @ r
    if m == "dense":
        return x + block(x, a, b) * (c[0] * s + c[1]).sigmoid()[:, None]
    j = s.topk(len(x) // 2).indices
    z = block(x[j], a, b)
    if m == "constant":
        z = z * c[0]
    if m in ("mirror", "clip"):
        u = c[0] * s[j] + c[1]
        z = z * (u.sigmoid() if m == "mirror" else u.clamp(0, 1))[:, None]
    y = x.clone()
    y[j] += z
    return y


def pack(m, *parts):
    return json.dumps([m, 16, 32, 0.5]).encode().ljust(128) + b"".join(
        v.detach().numpy().tobytes() for v in parts
    )


def load(b):
    p = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    return (
        json.loads(b[:128])[0],
        p[:512].reshape(16, 32),
        p[512:1024].reshape(32, 16),
        p[1024:1040],
        p[1040:],
    )


def run(seed, kind):
    t.manual_seed(seed)
    a, b = t.randn(16, 32) / 4, t.randn(32, 16) / 32**0.5
    d = t.nn.functional.normalize(t.randn(16), dim=0)

    def teacher(x):
        s = x @ d
        mask = select(s)
        g = mask * (2 * s - 1).sigmoid() if kind == "aligned" else mask
        return x + block(x, a, b) * g[..., None], mask

    xs = t.randn(200, 128, 16)
    ys, labels = teacher(xs)
    test = t.randn(4096, 16)
    y, truth = teacher(test)
    noisy = test + 0.01 * t.randn_like(test)
    r = t.zeros(16, requires_grad=True)
    opt = t.optim.Adam([r], lr=0.03)
    start = time.perf_counter()
    for x, l in zip(xs, labels):
        opt.zero_grad()
        t.nn.functional.binary_cross_entropy_with_logits(x @ r, l.float()).backward()
        opt.step()
    router_s = time.perf_counter() - start
    r = r.detach()
    for m in ["hard", "constant", "clip", "dense", "mirror"]:
        c = t.tensor(
            dict(hard=[], constant=[0.5], clip=[0.1, 0.25]).get(m, [0.5, 0.0]),
            requires_grad=True,
        )
        start = time.perf_counter()
        if c.numel():
            opt = t.optim.Adam([c], lr=0.03)
            for x, target in zip(xs, ys):
                opt.zero_grad()
                (forward(x, m, a, b, r, c) - target).square().mean().backward()
                opt.step()
        train = router_s + time.perf_counter() - start
        with t.no_grad():
            payload = pack(m, a, b, r, c)
            state = load(payload)
            out = forward(test, *state)
            assert t.equal(out, forward(test, m, a, b, r, c))
            times = []
            for _ in range(24):
                start = time.perf_counter()
                forward(test, *state)
                times.append(time.perf_counter() - start)
            active = 1 if m == "dense" else 0.5
            mask = select(test @ r)
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                error=float((out - y).square().sum() / (test - y).square().sum()),
                flip=0
                if m == "dense"
                else float((mask != select(noisy @ r)).float().mean()),
                router_agreement=float((mask == truth).float().mean()),
                model=len(payload),
                sha=hashlib.sha256(payload).hexdigest(),
                train_s=train,
                updates=400 if c.numel() else 200,
                eval_s=statistics.median(times[3:]),
                tokens=4096,
                active=active,
                mac_per_token=16 + 1024 * active,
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
