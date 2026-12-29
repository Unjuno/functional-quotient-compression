import numpy as np, time, json, csv, hashlib, sys
from pathlib import Path
from scipy.special import softmax, log_softmax

P = json.load(open("PROTOCOL.json"))
S = ["QKV".index(c) for c in P["title"]]
T = [j for j in range(3) if j not in S]


def rotate(x, t):
    a = x.reshape(len(x), len(S), 8, 2, 4)
    c = np.cos(t)[:, None, :, None]
    s = np.sin(t)[:, None, :, None]
    u, v = a[:, :, :, 0], a[:, :, :, 1]
    return np.stack([c * u - s * v, s * u + c * v], 3).reshape(x.shape)


def fit(m, y):
    a = y.mean(0, keepdims=True)
    if m == "bank":
        return [y]
    if m == "reduced":
        return [y[:3]]
    if m == "tie":
        return [a]
    if m == "gain":
        return [a, (a * y).sum(2, keepdims=True) / (a * a).sum(2, keepdims=True)]
    if m == "rank1":
        u, s, v = np.linalg.svd(y - a, full_matrices=False)
        return [a, u[:, :, :, :1] * s[:, :, None, :1], v[:, :, :1]]
    if m == "hyper":
        u, s, v = np.linalg.svd((y - a).reshape(4, -1), full_matrices=False)
        return [a, u[:, :2] * s[:2], v[:2]]
    for _ in range(150):
        b = np.repeat(a, 4, 0)

        def dot(q):
            return (y * q).reshape(4, len(S), 8, -1).sum((1, 3))

        t = np.arctan2(dot(rotate(b, np.full((4, 8), np.pi / 2))), dot(b))
        a = rotate(y, -t).mean(0, keepdims=True)
    return [a, t]


def pack(m, p):
    return json.dumps([m, S, [v.shape for v in p]]).encode().ljust(128) + b"".join(
        v.astype("<f4").tobytes() for v in p
    )


def decode(blob):
    m, s, sh = json.loads(blob[:128])
    assert s == S
    p = []
    i = 128
    for d in sh:
        x = np.frombuffer(blob, "<f4", int(np.prod(d)), i).reshape(d)
        p.append(x)
        i += x.nbytes
    assert i == len(blob)
    other, out, a = p[:3]
    n = len(out)
    if m in ["mirror", "first", "all"]:
        a = rotate(np.repeat(a, n, 0), p[3])
    if m == "hyper":
        a = a + (p[3] @ p[4]).reshape(4, len(S), 16, 4)
    if m == "rank1":
        a = a + p[3] @ p[4]
    if m == "gain":
        a = a * p[3]
    if m == "reduced":
        a = a[[0, 1, 2, 0]]
    w = np.empty((n, 3, 16, 4), "f")
    w[:, S] = a
    w[:, T] = other
    return w, out


def forward(w, o, x):
    q, k, v = [x[:, None] @ w[:, j] for j in range(3)]
    return (softmax(q @ k.swapaxes(-1, -2) / 2, axis=-1) @ v) @ o


def world(seed, kind):
    g = np.random.default_rng(seed)
    w = g.normal(0, 0.25, (4, 3, 16, 4))
    o = g.normal(0, 0.35, (4, 4, 16))
    if kind == "aligned":
        w[:, S] = rotate(np.repeat(w[:1, S], 4, 0), g.uniform(-1, 1, (4, 8)))
    y = w[:, S] + g.normal(0, 0.03, w[:, S].shape)
    cal = g.normal(size=(64, 8, 16)).astype("f")
    ref = softmax(forward(w, o, cal).sum(1), axis=-1)

    def select(a):
        h = forward(a, o, cal)
        loss = [
            -(ref * log_softmax(h.sum(1) - z, axis=-1)).sum(-1).mean()
            for z in h.transpose(1, 0, 2, 3)
        ]
        return np.delete(np.arange(4), np.argmin(loss))

    x = g.normal(size=(512, 8, 16)).astype("f")
    target = forward(w, o, x).sum(1)
    pr = softmax(target, axis=-1)

    def nll(z):
        return -(pr * log_softmax(z.astype(float), axis=-1)).sum(-1).mean()

    floor = nll(target)
    for m in ["bank", "three", "fullprune", "tie", "hyper", "first", "all", "mirror"]:
        start = time.perf_counter()
        if m in ["first", "all", "mirror"]:
            a, t = fit("mirror", y)
            keep = (
                select(rotate(np.repeat(a, 4, 0), t))
                if m == "mirror"
                else np.arange(4 if m == "all" else 3)
            )
            blob = pack(m, [w[keep][:, T], o[keep], a, t[keep]])
        elif m in ["three", "fullprune"]:
            keep = select(y) if m == "fullprune" else np.arange(3)
            blob = pack(m, [w[keep][:, T], o[keep], y[keep]])
        else:
            blob = pack(m, [w[:, T], o, *fit(m, y)])
        train = time.perf_counter() - start
        start = time.perf_counter()
        a, b = decode(blob)
        h = forward(a, b, x)
        z = h.sum(1)
        wall = time.perf_counter() - start
        assert np.array_equal(a, decode(bytes(bytearray(blob)))[0])
        score = nll(z)
        costs = [nll(z - v) - score for v in h.transpose(1, 0, 2, 3)]
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=score,
            excess=score - floor,
            utility=np.mean(costs),
            min_utility=min(costs),
            bytes=len(blob),
            fit_s=train,
            eval_s=wall,
            steps=150 if m in ["all", "first", "mirror"] else 0,
            macs_per_sequence=len(a) * (8 * 16 * 4 * 4 + 2 * 8 * 8 * 4),
            sha=hashlib.sha256(blob).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for s in P[stage]["worlds_or_seeds"]
        for k in ["aligned", "private"]
        for r in world(s, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for k in ["aligned", "private"]:
        for m in dict.fromkeys(r["mode"] for r in rows):
            print(
                k,
                m,
                np.mean(
                    [
                        [r[h] for h in ["excess", "bytes", "eval_s"]]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
