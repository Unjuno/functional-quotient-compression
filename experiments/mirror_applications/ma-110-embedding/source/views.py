import numpy as np, json, csv, time, hashlib, sys
from pathlib import Path
from scipy.special import log_softmax

p = json.loads(Path("PROTOCOL.json").read_text())
modes = [
    "tied",
    "bias",
    "gain",
    "rank2",
    "orthogonal",
    "dense",
    "global",
    "private",
    "mirror",
]


def rotate(x, a):
    u, v = x[..., ::2], x[..., 1::2]
    c, s = np.cos(a), np.sin(a)
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(x.shape)


def fit(m, x, y):
    if m == "tied":
        return []
    if m == "bias":
        return [(y - x).mean(1, keepdims=True)]
    if m == "gain":
        return [(x * y).sum(1, keepdims=True) / (x * x).sum(1, keepdims=True)]
    if m == "mirror":
        z = x[..., ::2] + 1j * x[..., 1::2]
        t = y[..., ::2] + 1j * y[..., 1::2]
        return [np.angle((z.conj() * t).sum(1, keepdims=True))]
    if m == "orthogonal":
        u, _, v = np.linalg.svd(x.transpose(0, 2, 1) @ y)
        return [u @ v]
    if m == "private":
        return [y]
    w = np.linalg.pinv(x) @ y
    if m == "dense":
        return [w]
    u, s, v = np.linalg.svd(w - np.eye(16, dtype="f"))
    return [u[:, :, :2] * s[:, None, :2], v[:, :2]]


def predict(m, e, ids, *a):
    x = np.broadcast_to(e, (4, 128, 16))
    if m == "global":
        x = rotate(x, a[0])
    if ids is not None:
        order = np.argsort(ids)
        x = x[:, order].reshape(16, 32, 16)
    if m == "bias":
        x = x + a[0]
    if m == "gain":
        x = x * a[0]
    if m == "mirror":
        x = rotate(x, a[0])
    if m == "rank2":
        x = x + (x @ a[0]) @ a[1]
    if m in ("orthogonal", "dense"):
        x = x @ a[0]
    if m == "private":
        x = a[0]
    if ids is not None:
        x = x.reshape(4, 128, 16)[:, np.argsort(order)]
    return x @ e.T / 4


def pack(m, ids, *a):
    return (
        json.dumps([m, ids is not None, [x.shape for x in a]]).encode().ljust(128)
        + (ids.tobytes() if ids is not None else b"")
        + b"".join(x.astype("<f4").tobytes() for x in a)
    )


def unpack(b):
    m, use, d = json.loads(b[:128])
    i = 256 if use else 128
    out = [m]
    for sh in d:
        x = np.frombuffer(b, "<f4", np.prod(sh), i).reshape(sh)
        i += x.nbytes
        out.append(x)
    assert i == len(b)
    return [m, out[1], np.frombuffer(b, "u1", 128, 128) if use else None, *out[2:]]


def world(seed, kind):
    g = np.random.default_rng(seed)
    e = g.normal(size=(128, 16)).astype("f")
    x = np.broadcast_to(e, (4, 128, 16))
    ids = g.permutation(128).astype("u1") % 4
    ang = (
        g.uniform(-1, 1, (4, 4, 8)).astype("f")[:, ids]
        if kind == "aligned"
        else g.uniform(-1, 1, (4, 128, 8)).astype("f")
    )
    y = rotate(x, ang)
    order = np.argsort(ids)
    held = np.broadcast_to(np.argsort(order) % 32 >= 24, (4, 128))
    target = log_softmax((y @ e.T / 4).astype(float), -1)
    pr = np.exp(target)
    for m in modes:
        start = time.perf_counter()
        labels = None
        if m == "private":
            a = [np.where(held[..., None], x, y)]
        elif m in ("tied", "global"):
            a = fit(
                "mirror" if m == "global" else m,
                x[~held].reshape(4, 96, 16),
                y[~held].reshape(4, 96, 16),
            )
        else:
            labels = ids
            a = fit(m, *[v[:, order].reshape(16, 32, 16)[:, :24] for v in (x, y)])
        blob = pack(m, labels, e, *a)
        args = unpack(blob)
        prep = time.perf_counter() - start
        out = predict(*args)
        np.testing.assert_array_equal(out, predict(m, e, labels, *a))
        start = time.perf_counter()
        for _ in range(40):
            predict(*args)
        wall = (time.perf_counter() - start) / 40
        log = log_softmax(out.astype(float), -1)
        kl = (pr * (target - log)).sum(-1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=-(pr * log).sum(-1)[held].mean(),
            excess=kl[held].mean(),
            seen=kl[~held].mean(),
            model=len(blob),
            fit_s=prep,
            eval_s=wall,
            macs=2048
            + (32 if m == "global" else 0)
            + dict(rank2=64, orthogonal=256, dense=256, mirror=32).get(m, 0),
            updates=0,
            sha=hashlib.sha256(blob).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for seed in json.load(open("PROTOCOL.json"))[stage]["worlds_or_seeds"]
        for k in ("aligned", "private")
        for r in world(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r["kind"], r["mode"], r["excess"], r["model"])
