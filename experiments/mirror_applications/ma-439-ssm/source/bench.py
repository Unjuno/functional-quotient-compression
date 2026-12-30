import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def pack(m, ids, p):
    h = json.dumps([m, ids, [a.shape for a in p]], separators=(",", ":")).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(a.astype("<f4").tobytes() for a in p)


def load(b):
    m, ids, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for shape in shapes:
        a = np.frombuffer(b, "<f4", int(np.prod(shape)), i).reshape(shape)
        parts.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, ids, parts


def fit(m, x, s):
    n = len(x)

    def logits(y):
        k = (y > 0).sum(0)
        return np.log((k + 0.5) / (n - k + 0.5))

    a = logits(x * s)
    if m == "independent":
        return logits(x)
    if m == "simple":
        return np.array([np.mean(a * (-1) ** np.arange(8))])
    if m == "mirror":
        slope, bias = np.polyfit(np.arange(8), np.log(np.maximum(0.01, abs(a))), 1)
        return np.array([np.exp(bias), -np.clip(np.exp(slope), 0.01, 1)])
    return a


def score(b, x):
    m, (k, prior), [a] = load(b)
    a = a.astype(float)
    if m == "mirror":
        a = a[0] * a[1] ** np.arange(k)
    if m == "simple":
        a = a[0] * (-1) ** np.arange(k)
    if m == "ar":
        p, q = np.log(prior), np.log(1 - prior)
        total = 0
        for z in (x * a).T:
            p = p - np.logaddexp(0, -z)
            q = q - np.logaddexp(0, z)
            t = np.logaddexp(p, q)
            total = total + t
            p = p - t
            q = q - t
        return total
    z = x * a
    pos = -np.logaddexp(0, -z).sum(1)
    if m == "independent":
        return pos
    return np.logaddexp(
        pos + np.log(prior), -np.logaddexp(0, z).sum(1) + np.log(1 - prior)
    )


def run(seed, kind):
    g = np.random.default_rng(seed)
    t = np.arange(8)
    l = 4 * (-0.94) ** t
    if kind == "stress":
        l[4:] *= -1
    s = g.choice([-1, 1], (6144, 1))
    x = np.where(g.random((6144, 8)) < 1 / (1 + np.exp(-s * l)), 1, -1)
    for m in ["independent", "explicit", "ar", "mirror", "simple"]:
        start = time.perf_counter()
        b = pack(m, [8, 0.5], [fit(m, x[:2048], s[:2048])])
        fit_s = time.perf_counter() - start
        lp = score(b, x[2048:])
        ts = []
        for _ in range(11):
            start = time.perf_counter()
            score(b, x[2048:])
            ts.append(time.perf_counter() - start)
        valid = np.exp(score(b, np.outer([-1, 1], (-1) ** t))).sum()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=-lp.mean(),
            valid=valid,
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=fit_s,
            eval_s=statistics.median(ts),
            packets_s=4096 / statistics.median(ts),
            rounds=8 if m == "ar" else 1,
            emissions=32768 if m == "independent" else 65536,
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
