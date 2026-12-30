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


def fit(c, y):
    net = torch.nn.Sequential(
        torch.nn.Linear(12, 32), torch.nn.Tanh(), torch.nn.Linear(32, 32)
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(300):
        opt.zero_grad()
        (net(c) - y).square().mean().backward()
        opt.step()
    return [p.detach() for p in net.parameters()]


def evaluate(p, c, x, m):
    a, b, *r = p
    if m == "full":
        gates = (c @ r[0]).softmax(-1)
        return (((x[:, None] @ a) @ b) * gates.mT[:, :, :, None]).sum(1)
    if m in ("fused", "top1"):
        g = (c @ r[0]).softmax(-1)
        z = g @ r[1] if m == "fused" else r[1][torch.arange(4)[:, None], g.argmax(-1)]
    elif m == "mean":
        z = r[0]
    else:
        if m == "linear":
            v = c @ r[0] + r[1]
        else:
            v = torch.tanh(c @ r[0].T + r[1]) @ r[2].T + r[3]
        z = v.view(-1, 4, 8).transpose(0, 1)
    return ((x @ a) * z) @ b


def run(seed, kind):
    torch.manual_seed(seed)
    a = rand(4, 64, 8) / 8
    b = rand(4, 8, 64) / 8**0.5
    w = rand(4, 12, 16) * (0.4 if kind == "aligned" else 3) / 12**0.5
    d = rand(4, 16, 8)
    train = rand(2048, 12)
    c = rand(512, 12)
    x = rand(4, 512, 64)
    z = ((train @ w).softmax(-1) @ d).transpose(0, 1).flatten(1)
    for m, mac in zip(
        ["full", "fused", "mirror", "linear", "mean", "top1"],
        [
            65536 + 768 + 4096,
            4096 + 768 + 512,
            4096 + 384 + 1024,
            4096 + 384,
            4096,
            4096 + 768,
        ],
    ):
        start = time.perf_counter()
        if m == "full":
            raw = pack(a[:, None] * d[:, :, None, :], b[:, None].repeat(1, 16, 1, 1), w)
        elif m in ("fused", "top1"):
            raw = pack(a, b, w, d)
        elif m == "mirror":
            raw = pack(a, b, *fit(train, z))
        elif m == "mean":
            raw = pack(a, b, z.mean(0).view(4, 1, 8))
        else:
            v = torch.linalg.lstsq(
                torch.cat([train, torch.ones(len(train), 1)], 1), z, driver="gelsd"
            ).solution
            raw = pack(a, b, v[:-1], v[-1])
        fit_s = time.perf_counter() - start
        p = load(raw)
        out, e = timed(lambda: evaluate(p, c, x, m))
        if m == "full":
            y = out
        kl = (y.softmax(-1) * (y.log_softmax(-1) - out.log_softmax(-1))).sum(-1).mean()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - y).square().sum() / y.square().sum()),
            kl=float(kl),
            model=len(raw),
            predictor=sum(v.numel() * 4 for v in p[2:]),
            mac=mac,
            sha=hashlib.sha256(raw).hexdigest(),
            fit_s=fit_s,
            eval_s=e,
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
