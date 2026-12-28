import numpy as np, json

ranks = dict(rank4=4, mirror=16, rank32=32)
modes = ["mean", "four", "dense", "global", "sinus"] + list(ranks)


def anchors(x, k):
    j = [0]
    while len(j) < k:
        d = (x @ x[j].T).max(1)
        d[j] = np.inf
        j.append(int(d.argmin()))
    return j


def features(m, x, j):
    if m == "sinus":
        return np.column_stack(
            [np.ones(len(x))]
            + [f(w * np.pi * x) for w in (1, 2) for f in (np.sin, np.cos)]
        )
    return np.exp((x @ x[j].T - 1) / 0.49)


def shared(m, x, bank, basis):
    y = bank if m == "four" else bank.mean(0)
    p = [x, y] + ([basis[: ranks[m]]] if m in ranks else [])
    return json.dumps([m, [a.shape for a in p], 0.7, 0.1]).encode().ljust(
        128
    ) + b"".join(a.astype("<f4").tobytes() for a in p)


def unpack(b):
    m, s, *_ = json.loads(b[:128])
    p = []
    i = 128
    for shape in s:
        a = np.frombuffer(b, "<f4", int(np.prod(shape)), i).reshape(shape)
        p.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, p


def code(m, p, y, j):
    h = json.dumps([m, len(j)]).encode().ljust(32)
    if m == "mean":
        return h
    x, a = p[:2]
    if m == "four":
        return (
            h + np.argsort(((a[:, j] - y) ** 2).mean((1, 2)))[:4].astype("u1").tobytes()
        )
    d = y - a[j]
    if m == "global":
        w = d.mean(0)
    else:
        if m in ranks:
            d = d @ p[2].T
        f = features(m, x, j)[j]
        if m == "sinus":
            d = f.T @ d
            f = f.T @ f
        w = np.linalg.solve(f + 0.1 * np.eye(len(f)), d)
    return h + w.astype("<f4").tobytes()


def predict(p, b):
    m, k = json.loads(b[:32])
    x, a = p[:2]
    if m == "mean":
        return a
    if m == "four":
        return a[list(b[32:])].mean(0)
    w = np.frombuffer(b[32:], "<f4")
    if m == "global":
        return a + w
    f = features(m, x, anchors(x, k))
    d = f @ w.reshape(f.shape[1], -1)
    return a + (d @ p[2] if m in ranks else d)
