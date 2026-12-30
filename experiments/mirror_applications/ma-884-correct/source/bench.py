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


def signed(x):
    return x * x[:, :1].sign()


def path(h, w):
    out = []
    for _ in range(8):
        h = (h @ w).tanh()
        out.append(h)
    return torch.stack(out)


def apply(m, p, x):
    w, a, *q = p
    h = x @ a
    c = x[:, :0]
    if m == "mixture":
        h = torch.where(x[:, :1] > 0, h, x @ q[0])
    elif q:
        c = signed(x) @ q[0]
        if m != "late":
            h = h + (c @ q[1] if len(q) == 2 else c)
    y = path(h, w)
    if m == "late":
        y[-1] += c
    return y, c


def run(seed, kind):
    torch.manual_seed(seed)
    w = torch.linalg.qr(rand(32, 32)).Q * 1.2
    base = rand(32, 32) / 6
    r = rand(32, 4) @ rand(4, 32) / 20
    d = rand(32, 32) / 10
    if kind == "aligned":
        d = r
    x = rand(1024, 32)
    t = x @ base + signed(x) @ d
    a, b = (torch.linalg.pinv(torch.cat([x, signed(x)], 1)) @ t).chunk(2)
    l = torch.linalg.pinv(x) @ t
    late = torch.linalg.pinv(signed(x)) @ (path(t, w)[-1] - path(x @ l, w)[-1])
    pos = x[:, 0] > 0
    mix = [torch.linalg.pinv(x[k]) @ t[k] for k in (pos, ~pos)]
    v = torch.linalg.svd(b).Vh[:4]
    q = torch.linalg.qr(rand(32, 4)).Q.T
    z = rand(512, 32)
    ref = path(z @ base + signed(z) @ d, w).double().log_softmax(-1)
    for m, f in dict(
        mirror=[a, b @ v.T, v],
        linear=[l],
        dense=[a, b],
        mixture=mix,
        late=[l, late],
        random=[a, b @ q.T, q],
    ).items():
        raw = pack(w, *f)
        p = load(raw)
        (y, c), e = timed(lambda: apply(m, p, z))
        kl = (ref.exp() * (ref - y.double().log_softmax(-1))).sum(-1).mean(-1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=kl.mean().item(),
            first=kl[0].item(),
            last=kl[-1].item(),
            model=len(raw),
            state=len(c[0].numpy().tobytes()),
            mac=9216 + sum(t.numel() for t in f[1:]),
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
