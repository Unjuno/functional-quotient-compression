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


def scan(r, x):
    a = np.exp(-np.exp(r))
    h = 0
    out = []
    for v in x:
        h = v + a * (h - v)
        out.append(h)
    return np.stack(out)


def decode(b, x):
    m, _, p = load(b)
    r = p[0] if len(p) == 1 else p[0] + np.repeat(p[1], 16 // p[1].shape[1], axis=1)
    return scan(r, x)


def add(m, base, history, y):
    if m == "overwrite":
        history.clear()
    if m in ["overwrite", "private"]:
        history.append(y)
        p = [np.stack(history)]
    else:
        k = {"scalar": 1, "mirror": 2, "four": 4}[m]
        history.append((y - base).reshape(k, -1).mean(1))
        p = [base, np.stack(history)]
    return pack(m, [], p)


def run(seed, kind):
    g = np.random.default_rng(seed)
    base = g.uniform(-3, -0.5, 16)
    shift = g.normal(0, 0.6, (16, 16))
    r = base + (np.repeat(shift[:, :2], 8, axis=1) if kind == "aligned" else shift)
    obs = r + g.normal(0, 0.1, (32, 16, 16)).mean(0)
    x = g.normal(size=(128, 16, 16)).astype("f")
    target = scan(r, x)
    for m in ["overwrite", "scalar", "mirror", "four", "private"]:
        history = []
        before = []
        sizes = []
        fit = 0
        for i, y in enumerate(obs):
            t = time.perf_counter()
            b = add(m, base, history, y)
            fit += time.perf_counter() - t
            sizes.append(len(b))
            pred = decode(b, x[:, i : i + 1])[:, -1]
            before.append(np.mean((pred - target[:, i]) ** 2))
        after = np.mean((decode(b, x) - target) ** 2, axis=(0, 2))
        ts = []
        for _ in range(9):
            t = time.perf_counter()
            decode(b, x)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=after.mean(),
            initial=np.mean(before),
            drift=max(abs(after - before)),
            retained=int(sum(after < 0.0001)),
            model=len(b),
            increment=sizes[-1] - sizes[-2],
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            updates=x.size,
            vectors_s=2048 / statistics.median(ts),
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
