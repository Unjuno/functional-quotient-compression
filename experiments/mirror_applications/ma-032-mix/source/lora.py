import numpy as np, sys, json, csv, hashlib, time
from scipy.special import ndtr
from pathlib import Path


def gelu(x):
    return x * ndtr(x)


J = np.kron(np.eye(2), [[0, -1], [1, 0]])


def fit(m, a, b, x, y):
    h = gelu(x @ a)
    if m == "bank":
        u, s, v = np.linalg.svd(np.linalg.pinv(x) @ y, full_matrices=False)
        return [u[:, :, :4] * s[:, None, :4], v[:, :4]]
    w = np.linalg.pinv(h) @ y
    if m == "independent":
        return [a, w]
    if m == "hyper":
        u, s, v = np.linalg.svd(w.reshape(8, -1), full_matrices=False)
        return [a, u[:, :2] * s[:2], v[:2]]
    f = np.stack([h @ b, h @ J @ b], -1) if m != "gate" else h[:, :, None, :] * b.T
    c = (np.linalg.pinv(f.reshape(8, -1, f.shape[-1])) @ y.reshape(8, -1, 1))[:, :, 0]
    if m == "mirror":
        c = np.arctan2(c[:, 1:], c[:, :1])
    return [a, b, c]


def pack(m, p):
    return json.dumps([m, [v.shape for v in p]]).encode().ljust(128) + b"".join(
        v.astype("<f4").tobytes() for v in p
    )


def predict(blob, x):
    m, sh = json.loads(blob[:128])
    p = []
    i = 128
    for d in sh:
        z = np.frombuffer(blob, "<f4", int(np.prod(d)), i).reshape(d)
        i += z.nbytes
        p.append(z)
    assert i == len(blob)
    a, b = p[:2]
    if m == "bank":
        return x @ a @ b
    h = gelu(x @ a)
    if m == "independent":
        return h @ b
    c = p[2]
    if m == "hyper":
        return h @ (b @ c).reshape(8, 4, 32)
    if m == "gate":
        return (h * c[:, None, :]) @ b
    if m == "mirror":
        c = np.c_[np.cos(c), np.sin(c)]
    return (h * c[:, None, :1] + (h @ J.astype("f")) * c[:, None, 1:]) @ b


def world(seed, kind):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 0.15, (32, 4))
    b = rng.normal(0, 0.15, (4, 32))
    t = rng.uniform(-1, 1, (8, 1, 1))
    w = (
        (np.cos(t) * np.eye(4) + np.sin(t) * J) @ b
        if kind == "aligned"
        else rng.normal(0, 0.15, (8, 4, 32))
    )
    x = rng.normal(size=(8, 128, 32))
    y = gelu(x @ a) @ w + rng.normal(0, 0.01, (8, 128, 32))
    z = rng.normal(size=(8, 512, 32)).astype("f")
    target = gelu(z @ a) @ w
    for m in ["bank", "independent", "hyper", "gate", "free", "mirror"]:
        start = time.perf_counter()
        blob = pack(m, fit(m, a, b, x, y))
        fit_s = time.perf_counter() - start
        start = time.perf_counter()
        out = predict(blob, z)
        wall = time.perf_counter() - start
        assert np.array_equal(out, predict(bytes(bytearray(blob)), z))
        err = ((out - target) ** 2).mean((1, 2))
        yield dict(
            kind=kind,
            mode=m,
            seed=seed,
            mse=err.mean(),
            worst=err.max(),
            bytes=len(blob),
            macs=256 + 16 * (m in ["free", "mirror"]),
            fit_s=fit_s,
            eval_s=wall,
            updates=0,
            sha=hashlib.sha256(blob).hexdigest(),
        )


protocol = json.load(open("PROTOCOL.json"))
if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for s in protocol[stage]["worlds_or_seeds"]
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
                        [r[h] for h in ["mse", "bytes", "eval_s"]]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
