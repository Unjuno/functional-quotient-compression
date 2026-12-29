import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def logits(m, p, x, i):
    if m == "raw":
        return x
    if m == "private":
        return p[i] * x + p[i + 3]
    z = p[0] * x + p[1]
    if m == "shared":
        return z
    if m == "bias":
        return z + p[2 + i]
    return z * p[2 + i].exp()


def fit(m, x, y):
    p = t.zeros(dict(full=0, raw=0, shared=2, private=6).get(m, 5), requires_grad=True)
    if p.numel():
        opt = t.optim.Adam([p], lr=0.05)
        z = x.cumsum(1)[:, :3]
        target = (z.sign() == y[:, None]).float()
        for _ in range(250):
            opt.zero_grad()
            pred = t.stack([logits(m, p, z[:, i].abs(), i) for i in range(3)], 1)
            t.nn.functional.binary_cross_entropy_with_logits(pred, target).backward()
            opt.step()
    return p.detach()


def pack(m, p):
    return (
        json.dumps([m, 4, 0.85, "sum-sign"]).encode().ljust(128) + p.numpy().tobytes()
    )


def load(b):
    m, _, cut, _ = json.loads(b[:128])
    return (
        m,
        t.frombuffer(bytearray(b[128:]), dtype=t.float32)
        if len(b) > 128
        else t.empty(0),
        cut,
    )


def forward(x, m, p, cut, audit=False):
    n = len(x)
    if m == "full":
        return x.sum(1).sign(), t.full((n,), 4), []
    j = t.arange(n)
    margin = t.zeros(n)
    pred = t.empty(n)
    depth = t.empty(n, dtype=t.long)
    trace = []
    for i in range(4):
        margin = margin + x[j, i]
        if i == 3:
            pred[j] = margin.sign()
            depth[j] = 4
            break
        conf = logits(m, p, margin.abs(), i).sigmoid()
        stop = conf >= cut
        if audit:
            trace.append((j, conf, margin.sign(), stop))
        ids = j[stop]
        pred[ids] = margin[stop].sign()
        depth[ids] = i + 1
        j, margin = j[~stop], margin[~stop]
    return pred, depth, trace


def ece(p, c):
    if not len(p):
        return None
    return float(
        t.zeros(15)
        .scatter_add_(0, (p * 15).long().clamp_max(14), p - c.float())
        .abs()
        .sum()
        / len(p)
    )


def run(seed, kind):
    t.manual_seed(seed)
    mu = t.tensor([0.25, 0.5, 1.0, 1.5] if kind == "aligned" else [0.65] * 4)

    def sample(n):
        y = t.randint(2, (n,)) * 2 - 1
        return y[:, None] * mu + t.randn(n, 4), y

    xs, ys = sample(4096)
    x, y = sample(8192)
    for m in ["raw", "shared", "bias", "private", "full", "mirror"]:
        start = time.perf_counter()
        p = fit(m, xs, ys)
        train = time.perf_counter() - start
        b = pack(m, p)
        state = load(b)
        assert t.equal(p, state[1])
        pred, depth, trace = forward(x, *state, True)
        cal = accepted = None
        reached = 0
        if trace:
            j, prob, label, stop = [t.cat(a) for a in zip(*trace)]
            correct = label == y[j]
            cal = ece(prob, correct)
            accepted = ece(prob[stop], correct[stop])
            reached = len(j)
        times = []
        for _ in range(24):
            start = time.perf_counter()
            forward(x, *state)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            ece=cal,
            accepted=accepted,
            accuracy=float((pred == y).float().mean()),
            depth=float(depth.float().mean()),
            counts=t.bincount(depth, minlength=5)[1:].tolist(),
            decisions=reached,
            model=len(b),
            router=len(b) - 128,
            sha=hashlib.sha256(b).hexdigest(),
            updates=250 if p.numel() else 0,
            train_s=train,
            eval_s=statistics.median(times[3:]),
            examples=len(x),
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
