import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax

x = np.arange(16)
ctx = np.arange(4096) % 64


def load(b):
    m, h, v, meta = json.loads(b[:128])
    assert (h, v) == (64, 16)
    a = []
    i = 128
    for typ, s in meta:
        z = np.frombuffer(b, typ, np.prod(s), i).reshape(s)
        a.append(z)
        i += z.nbytes
    assert i == len(b)
    return m, a


idx = np.arange(64)[:, None]


def teacher(seed, kind):
    g = np.random.default_rng(seed)
    weights = np.sort(softmax(g.normal(size=(64, 16)), 1), 1)[:, ::-1].astype("<f4")

    def order():
        shifts = g.permutation(x[1:])[:3]
        rows = []
        for _ in range(64):
            a = g.permutation(x)
            if kind == "aligned":
                for j, shift in enumerate(shifts, 1):
                    k = np.where(a == (a[0] + shift) % 16)[0][0]
                    a[j], a[k] = a[k], a[j]
            rows.append(a)
        return np.array(rows)

    u, v = order(), order()
    p = np.empty_like(weights)
    p[idx, u] = weights
    t = np.empty_like(p, dtype="u1")
    t[idx, u] = v
    return p, t


def top(p, t):
    y = np.argsort(-p, axis=1)[:, :4]
    return np.stack([y, t[np.arange(len(t))[:, None], y]], -1).astype("u1")


def export(m, p, t):
    pairs = top(p, t)
    offsets = []
    for j in range(1, 4):
        values, counts = np.unique(
            (pairs[:, j] - pairs[:, 0]) % 16, axis=0, return_counts=True
        )
        offsets.append(values[counts.argmax()])
    extras = dict(
        ar=[],
        single=[pairs[:, :1]],
        ptp=[pairs],
        mtp=[pairs[:, :2]],
        step=[pairs[:, :1], offsets[0]],
        mirror=[pairs[:, :1], np.array(offsets)],
    )
    a = [p, t] + extras[m]
    return json.dumps([m, 64, 16, [(v.dtype.str, v.shape) for v in a]]).encode().ljust(
        128
    ) + b"".join(v.tobytes() for v in a)


def propose(m, a, c):
    if m == "ar":
        return top(*a)[c]
    first = a[2][c]
    if m == "mtp":
        return np.stack([first[:, [0, 0, 1, 1], 0], first[:, [0, 1, 0, 1], 1]], -1)
    if m in ("mirror", "step"):
        delta = a[3] if m == "mirror" else np.arange(1, 4, dtype="u1")[:, None] * a[3]
        return np.concatenate([first, (first + delta) % 16], 1)
    return first


def beam(m, a, c):
    d = propose(m, a, c)
    u, v = d.transpose(2, 0, 1)
    valid = a[1][c[:, None], u] == v
    return d, valid, a[0][c[:, None], u] * valid


def run(seed, kind):
    p, t = teacher(seed, kind)
    for m in ["ar", "mtp", "ptp", "step", "single", "mirror"]:
        b = export(m, p, t)
        args = load(b)
        d, valid, scores = beam(*args, idx[:, 0])
        np.testing.assert_equal(d, beam(*load(bytes(bytearray(b))), idx[:, 0])[0])
        prob = p.astype(float)
        prob /= prob.sum(1, keepdims=True)
        support = np.zeros_like(prob)
        support[np.broadcast_to(idx, valid.shape)[valid], d[:, :, 0][valid]] = 1
        q = prob * support
        hit = q.sum(1)
        np.testing.assert_allclose(scores.max(1), p.max(1))
        nll = -(prob * np.log((1 - 1e-8) * q / hit[:, None] + 1e-8 / 256)).sum(1).mean()
        start = time.perf_counter()
        for _ in range(50):
            beam(*args, ctx)
        wall = time.perf_counter() - start
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=nll,
            hit=hit.mean(),
            valid=valid.mean(),
            model=len(b),
            eval_s=wall,
            candidate_tokens_s=50 * 8192 * d.shape[1] / wall,
            contexts_s=50 * 4096 / wall,
            verified_pairs=d.shape[1],
            sort_width=16 if m == "ar" else 0,
            updates=0,
            sha=hashlib.sha256(b).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for s in json.load(open("PROTOCOL.json"))[stage]["worlds_or_seeds"]
        for k in ["aligned", "private"]
        for r in run(s, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r["mode"], r["valid"], r["model"])
