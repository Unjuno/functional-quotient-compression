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


axes = "srh"


def forward(x, m, _, p):
    if m == "dense":
        return x @ p[0]
    y = x.copy()
    if "s" in m:
        y *= p[0][:, None]
    if "r" in m:
        z = p[m.index("r")][:, None]
        c, s = np.cos(z), np.sin(z)
        a, b = y[:, :, ::2], y[:, :, 1::2]
        y = np.stack([a * c - b * s, a * s + b * c], -1).reshape(x.shape)
    if "h" in m:
        y[:, :, 12:] += y[:, :, :4] * p[-1][:, None]
    return y


def extract(d, m):
    if m == "dense":
        return [d]
    i = np.arange(16)
    a, b = d[:, i, i], d[:, i, i ^ 1]
    p = []
    if "s" in m:
        p.append(np.hypot(a, b))
    if "r" in m:
        p.append(np.arctan2(b[:, ::2], a[:, ::2]))
    if "h" in m:
        base = forward(np.tile(np.eye(16, dtype="f"), (16, 1, 1)), m[:-1], 0, p)
        u = base[:, :, :4]
        p.append((u * d[:, :, 12:]).sum(1) / (u * u).sum(1))
    return p


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def rand(n):
        return rng.standard_normal((16, n, 16)).astype("f")

    params = [
        rng.uniform(l, h, (16, n)).astype("f")
        for l, h, n in [(0.5, 1.5, 16), (-1, 1, 8), (-0.8, 0.8, 4)]
    ]
    stress = np.eye(16, dtype="f") + 0.15 * rand(16)

    def truth(x):
        if kind == "stress":
            return x @ stress
        if kind in axes:
            return forward(x, kind, 0, [params[axes.index(kind)]])
        return forward(x, axes, 0, params)

    train, test = rand(128), rand(512)
    y = truth(test)
    labels = truth(train)
    start = time.perf_counter()
    d = np.stack([np.linalg.lstsq(a, b, rcond=None)[0] for a, b in zip(train, labels)])
    elapsed = time.perf_counter() - start
    for m in ["id", "s", "r", "h"] + (
        [] if kind in axes else ["sr", "sh", "rh", "srh", "dense"]
    ):
        start = time.perf_counter()
        p = extract(d, m)
        fit = elapsed + time.perf_counter() - start
        b = pack(m, 16, p)
        state = load(b)
        np.testing.assert_allclose(
            forward(test, *state), forward(test, m, 16, p), atol=1e-5
        )
        times = []
        for _ in range(39):
            start = time.perf_counter()
            out = forward(test, *state)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode="mirror" if m == axes else m,
            error=float(((out - y) ** 2).sum() / (y * y).sum()),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=fit,
            eval_s=statistics.median(times[8:]),
            examples=8192,
            mults=256
            if m == "dense"
            else sum(dict(s=16, r=32, h=4).get(i, 0) for i in m),
        )


def check(rows):
    for a in axes:

        def avg(m):
            return statistics.mean(
                r["error"] for r in rows if r["kind"] == a and r["mode"] == m
            )

        print(a, avg(a), min(avg(b) for b in ["id", *axes] if b != a))
        assert avg(a) < 0.001 and avg(a) + 0.01 < min(
            avg(b) for b in ["id", *axes] if b != a
        )


if __name__ == "__main__":
    path = Path("runs/gates.json")
    if sys.argv[1] == "gate":
        rows = [r for a in axes for s in range(415101, 415104) for r in run(s, a)]
        path.write_text(json.dumps(rows, indent=2))
        check(rows)
        sys.exit()
    check(json.loads(path.read_text()))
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
