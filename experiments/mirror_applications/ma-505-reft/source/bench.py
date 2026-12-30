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


def fit(m, y, rand):
    if m == "private":
        return [y]
    k = {"rank7": 7, "rank10": 10}.get(m, 4)
    s = np.zeros_like(y)
    for _ in range(12):
        u, d, v = np.linalg.svd(y - s, full_matrices=False)
        a = u[:, :k] * d[:k]
        b = v[:k]
        if m not in ["random", "mirror"]:
            return [a, b]
        r = y - a @ b
        i = rand if m == "random" else abs(r).argsort(1)[:, -3:]
        z = np.take_along_axis(r, i, 1)
        s.fill(0)
        np.put_along_axis(s, i, z, 1)
    return [a, b, i, z]


def decode(buf, x):
    m, _, p = load(buf)
    y = p[0] if len(p) == 1 else p[0] @ p[1]
    if len(p) == 4:
        y[np.arange(len(y))[:, None], p[2].astype(int)] += p[3]
    return x + y[:, None]


def run(seed, kind):
    g = np.random.default_rng(seed)
    y = g.normal(size=(64, 4)) @ g.normal(size=(4, 64)) / 2
    i = g.random(y.shape).argsort(1)[:, :3]
    s = np.zeros_like(y)
    np.put_along_axis(s, i, g.choice([-1, 1], i.shape), 1)
    dense = g.normal(0, np.sqrt(3 / 64), y.shape)
    y += s if kind == "aligned" else dense
    obs = y + g.normal(0, 0.1, (32, 64, 64)).mean(0)
    rand = g.random(y.shape).argsort(1)[:, :3]
    x = g.normal(size=(128, 64)).astype("f")
    target = x + y[:, None]
    for m in ["shared", "rank7", "rank10", "random", "mirror", "private"]:
        t = time.perf_counter()
        p = fit(m, obs, rand)
        buf = pack(m, [], p)
        fit_s = time.perf_counter() - t
        pred = decode(buf, x)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(buf, x)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=np.mean((pred - target) ** 2),
            output=np.mean((np.tanh(pred) - np.tanh(target)) ** 2),
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit_s,
            mac=0 if len(p) == 1 else 4096 * len(p[1]),
            private_entries=192 if len(p) == 4 else 4096 if len(p) == 1 else 0,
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
