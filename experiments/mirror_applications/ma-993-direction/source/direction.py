import numpy as np, json, csv, time, hashlib, sys
from pathlib import Path
from data import load
from fetch import fetch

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


def run(stage):
    ids = list(range(1, 31)) + list(
        range(31, 37) if stage == "development" else range(49, 55)
    )
    prov = [fetch(i) for i in ids]
    data = [load(i) for i in ids]
    x = data[0][1]
    assert all(np.allclose(d[1], x) for d in data)
    bank = np.stack([d[0].reshape(793, 210) for d in data[:30]])
    start = time.perf_counter()
    r = (bank - bank.mean(0)).reshape(-1, 210).astype(float)
    basis = np.linalg.eigh(r.T @ r)[1].T[::-1]
    fit = time.perf_counter() - start
    rows = []
    for m in modes:
        s = shared(m, x, bank, basis)
        _, p = unpack(s)
        sha = hashlib.sha256(s).hexdigest()
        for k in [5, 32]:
            j = anchors(x, k)
            held = np.delete(np.arange(793), j)
            for i, (y, _) in zip(ids[30:], data[30:]):
                y = y.reshape(793, 210)
                start = time.perf_counter()
                b = code(m, p, y[j], j)
                enc = time.perf_counter() - start
                z = predict(p, b)
                assert np.array_equal(z, predict(p, bytes(bytearray(b))))
                start = time.perf_counter()
                for _ in range(5):
                    predict(p, b)
                us = (time.perf_counter() - start) * 2e5
                d = (z - y)[held].reshape(-1, 2, 105)
                rows.append(
                    dict(
                        listener=i,
                        k=k,
                        mode=m,
                        shared_bytes=len(s),
                        private_bytes=len(b),
                        total100=len(s) + 100 * len(b),
                        lsd=float(np.sqrt((d * d).mean(-1)).mean()),
                        ild=float(np.sqrt(((d[:, 0] - d[:, 1]) ** 2).mean())),
                        us=us,
                        encode_s=enc,
                        pca_s=fit if m in ranks else 0,
                        updates=0,
                        test=len(held),
                        shared_sha=sha,
                        sha256=hashlib.sha256(b).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(
        json.dumps(dict(rows=rows, provenance=prov), indent=2)
    )
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            *[
                np.mean(
                    [
                        [
                            v[h]
                            for h in ["private_bytes", "total100", "lsd", "ild", "us"]
                        ]
                        for v in rows
                        if v["mode"] == m and v["k"] == k
                    ],
                    0,
                )
                .round(4)
                .tolist()
                for k in [5, 32]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
