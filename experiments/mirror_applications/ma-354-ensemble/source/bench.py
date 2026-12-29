import torch as t, json, time, csv, statistics, sys, hashlib
from pathlib import Path

t.set_num_threads(1)


def pack(m, w, f):
    n = dict(two=2, four=4).get(m, 8)
    return (
        json.dumps([m, n, 16, 5, 3, 354]).encode().ljust(128)
        + w.numpy().tobytes()
        + f[:n].numpy().tobytes()
    )


def load(b):
    m, n, d, c, q, s = json.loads(b[:128])
    a = t.frombuffer(bytearray(b[128:]), dtype=t.float32)
    return m, a[: d * c].reshape(d, c), a[d * c :].reshape(n, d), q, s


def views(x, w, f):
    return ((x[:, None] * f) @ w).softmax(-1)


def forward(x, m, w, f, q, s):
    if m in ["two", "four", "eight"]:
        return views(x, w, f).mean(1), len(f)
    pair = views(x, w, f[:2])
    p = pair.mean(1)
    if m == "mirror":
        score = (pair[:, 0] - pair[:, 1]).square().sum(1)
    elif m == "entropy":
        score = -(p * p.clamp_min(1e-30).log()).sum(1)
    else:
        score = t.rand(len(x), generator=t.Generator().manual_seed(s))
    j = score.topk(len(x) // q).indices
    p[j] = (2 * p[j] + views(x[j], w, f[2:]).sum(1)) / 8
    return p, 2 + 6 * len(j) / len(x)


def metrics(p, y):
    conf, cls = p.max(1)
    correct = y.gather(1, cls[:, None]).flatten()
    bins = (conf * 15).long().clamp_max(14)
    ece = t.zeros(15).scatter_add_(0, bins, conf - correct).abs().sum() / len(p)
    return dict(
        nll=float(-(y * p.clamp_min(1e-30).log()).sum(1).mean()),
        ece=float(ece),
        acc=float(correct.mean()),
    )


def run(seed, kind):
    t.manual_seed(seed)
    w = t.randn(16, 5) * 0.4

    def factors():
        f = t.ones(8, 16)
        f[:, 8:] += 0.7 * t.randn(8, 8)
        return f

    f = factors()
    x = t.randn(3072, 16)
    x[:2048, 8:] *= 0.1
    x[2048:, 8:] *= 2
    y = views(x, w, f if kind == "aligned" else factors()).mean(1)
    for m in ["two", "four", "eight", "entropy", "random", "mirror"]:
        b = pack(m, w, f)
        state = load(b)
        assert t.equal(state[1], w) and t.equal(state[2], f[: len(state[2])])
        times = []
        for _ in range(24):
            start = time.perf_counter()
            p, count = forward(x, *state)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            **metrics(p, y),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(times[3:]),
            examples=len(x),
            active=count,
            mac_per_example=80 * count,
            scales_per_example=16 * count,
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
