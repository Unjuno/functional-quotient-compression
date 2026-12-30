import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def cluster(y, m, g):
    x = unit(y)
    if m == "random":
        j = g.permutation(len(x)) % 16
        s = np.ones(len(x))
    else:

        def score(c):
            a = x @ c.T
            return abs(a) if m != "unsigned" else a

        c = x[:1]
        for _ in range(15):
            c = np.vstack([c, x[score(c).max(1).argmin()]])
        for _ in range(15):
            j = score(c).argmax(1)
            s = (
                np.where((x * c[j]).sum(1) < 0, -1, 1)
                if m != "unsigned"
                else np.ones(len(x))
            )
            c = unit(
                np.stack([(x[j == i] * s[j == i, None]).sum(0) for i in range(16)])
            )
    count = np.bincount(j, minlength=16)
    a = np.zeros((16, 32), "f")
    np.add.at(a, j, y * s[:, None])
    a /= np.maximum(count, 1)[:, None]
    return a, ((j + 1) * s).astype("i1"), count


def update(a, ids, n, y):
    new = []
    for v in y:
        r = unit(a) @ v
        j = abs(r).argmax()
        s = 1 if r[j] >= 0 else -1
        n[j] += 1
        a[j] += (s * v - a[j]) / n[j]
        new.append(s * (j + 1))
    return a, np.r_[ids, np.array(new, "i1")], n


def pack(m, a, ids):
    return (
        json.dumps([m, len(a), 32]).encode().ljust(128)
        + a.astype("<f4").tobytes()
        + ids.tobytes()
    )


def decode(b):
    m, n, d = json.loads(b[:128])
    a = np.frombuffer(b, "<f4", n * d, 128).reshape(n, d)
    if m == "explicit":
        return a.copy()
    i = np.frombuffer(b, "i1", offset=128 + 4 * n * d)
    return a[abs(i) - 1] * np.sign(i)[:, None]


def run(seed, kind):
    g = np.random.default_rng(seed)
    atoms = g.normal(size=(16, 32))
    label = np.concatenate([g.permutation(64) % 16 for _ in range(8)])
    target = atoms[label] * g.choice([-1, 1], (512, 1)) + g.normal(
        0, 0.03 if kind == "aligned" else 0.6, (512, 32)
    )
    y = (target + g.normal(0, 0.2, (4, 512, 32)).mean(0)).astype("f")
    for m in ["explicit", "random", "unsigned", "stream", "mirror"]:
        start = time.perf_counter()
        before = []
        for t in range(64, 513, 64):
            if m == "explicit":
                a = y[:t]
                ids = np.array([], "i1")
            elif m == "stream" and t > 64:
                a, ids, n = update(a, ids, n, y[t - 64 : t])
            else:
                a, ids, n = cluster(y[:t], m, g)
            b = pack(m, a, ids)
            before.append(np.mean((decode(b)[-64:] - target[t - 64 : t]) ** 2, 1))
        fit = time.perf_counter() - start
        err = np.mean((decode(b) - target) ** 2, 1)
        purity = (
            sum(
                np.bincount(label[abs(ids) == j], minlength=16).max()
                for j in range(1, 17)
            )
            / 512
            if len(ids)
            else 1.0
        )
        ts = []
        for _ in range(11):
            start = time.perf_counter()
            decode(b)
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err.mean(),
            retained=np.mean(err < 0.05),
            drift=np.mean(err - np.concatenate(before)),
            purity=purity,
            model=len(b),
            extra_training=n.nbytes
            if m == "stream"
            else 0
            if m == "explicit"
            else y.nbytes,
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            sign_mult=16384 if len(ids) else 0,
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
