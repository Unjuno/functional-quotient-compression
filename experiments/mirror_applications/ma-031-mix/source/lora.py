import numpy as np, time, json, sys, csv, hashlib, io
from pathlib import Path

protocol = json.load(open("PROTOCOL.json"))
side = "IA3"


def basis():
    t = np.arange(32) * np.pi / 16
    return np.stack([np.cos(t), -np.sin(t)])


def fit(m, w, y):
    if m == "bank":
        u, s, v = np.linalg.svd(y, full_matrices=False)
        return [u[:, :, :4] * s[:, None, :4], v[:, :4]]
    g = (w * y).sum(2) / (w * w).sum(1)
    if m == "ia3":
        return [g]
    if m == "scalar":
        return [g.mean(1, keepdims=True)]
    if m == "hyper":
        u, s, v = np.linalg.svd(g, full_matrices=False)
        return [u[:, :2] * s[:2], v[:2]]
    c = g @ np.linalg.pinv(basis())
    return [c] if m == "linear" else [np.arctan2(c[:, 1:], c[:, :1])]


def pack(m, base, args):
    p = [base, *args]
    return json.dumps([m, side, [x.shape for x in p]]).encode().ljust(128) + b"".join(
        x.astype("<f4").tobytes() for x in p
    )


def decode(blob):
    m, r, sh = json.loads(blob[:128])
    assert r == side
    p = []
    i = 128
    for shape in sh:
        z = np.frombuffer(blob, "<f4", int(np.prod(shape)), i).reshape(shape)
        p.append(z)
        i += z.nbytes
    assert i == len(blob)
    base = p.pop(0)
    if m == "bank":
        return base, p[0] @ p[1]
    g = p[0]
    if m == "hyper":
        g = g @ p[1]
    if m == "linear":
        g = g @ basis()
    if m == "mirror":
        g = 0.25 * np.c_[np.cos(g), np.sin(g)] @ basis()
    return base, g.astype("f")[:, :, None] * base


def world(seed, kind):
    g = np.random.default_rng(seed)
    n = lambda *s: g.normal(0, 0.15, s)
    base = n(32, 32)
    theta = g.uniform(-np.pi, np.pi, (8, 1))
    gains = (
        0.25 * np.cos(theta + np.arange(32) * np.pi / 16)
        if kind == "aligned"
        else g.normal(0, 0.25, (8, 32))
    )
    y = gains[:, :, None] * base
    noisy = y + g.normal(0, 0.01, y.shape)
    x = g.normal(size=(8, 512, 32)).astype("f")
    for m in ["bank", "ia3", "scalar", "linear", "hyper", "mirror"]:
        start = time.perf_counter()
        blob = pack(m, base, fit(m, base, noisy))
        fit_s = time.perf_counter() - start
        start = time.perf_counter()
        w, d = decode(blob)
        pred = x @ (w + d).transpose(0, 2, 1)
        wall = time.perf_counter() - start
        assert np.array_equal(d, decode(bytes(bytearray(blob)))[1])
        err = np.mean((pred - x @ (base + y).transpose(0, 2, 1)) ** 2, (1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            mse=err.mean(),
            worst=err.max(),
            bytes=len(blob),
            adapter=len(blob) - 4096,
            fit_s=fit_s,
            eval_s=wall,
            macs=1024,
            updates=0,
            sha=hashlib.sha256(blob).hexdigest(),
        )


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
                        [r[h] for h in ["mse", "adapter", "eval_s"]]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
