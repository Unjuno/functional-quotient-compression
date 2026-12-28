import numpy as np, sys, json, time, csv, hashlib
from pathlib import Path

protocol = json.load(open("PROTOCOL.json"))


def basis(a, b):
    return np.stack([b @ a, b @ np.kron(np.eye(2), [[0, -1], [1, 0]]) @ a])


def encode(m, j, y, f):
    c = y.ravel() @ np.linalg.pinv(f.reshape(2, -1))
    t = np.arctan2(c[1], c[0])
    if m not in ["linear", "hyper"]:
        c = np.array([np.cos(t), np.sin(t)])
    rmse = np.mean((y - np.einsum("i,ijk->jk", c, f)) ** 2) ** 0.5
    if (
        m == "bank"
        or (m == "fixed" and j < 4)
        or (m in ["linear", "mirror"] and rmse > 0.025)
    ):
        u, s, v = np.linalg.svd(y, full_matrices=False)
        return (
            b"P"
            + np.r_[(u[:, :4] * s[:4]).ravel(), v[:4].ravel()].astype("<f4").tobytes()
        )
    if m in ["linear", "hyper"]:
        return b"L" + c.astype("<f4").tobytes()
    return b"A" + np.array([t], "<f4").tobytes()


def decode(blob):
    m = blob[:128].strip().decode()
    i = 128

    def take(n):
        nonlocal i
        x = np.frombuffer(blob, "<f4", n, i)
        i += 4 * n
        return x

    base = take(1024).reshape(32, 32)
    if m != "bank":
        f = basis(take(128).reshape(4, 32), take(128).reshape(32, 4))
    out = []
    while i < len(blob):
        tag = blob[i : i + 1]
        i += 1
        if tag == b"P":
            d = take(128).reshape(32, 4) @ take(128).reshape(4, 32)
        else:
            if tag == b"A":
                t = take(1)[0]
                c = np.array([np.cos(t), np.sin(t)])
            else:
                assert tag == b"L"
                c = take(2)
            d = np.einsum("i,ijk->jk", c, f)
        out.append(base + d.astype("f"))
    return np.stack(out)


def world(seed, kind):
    g = np.random.default_rng(seed)
    n = lambda *s: g.normal(0, 0.15, s)
    base = n(32, 32)
    a = n(4, 32)
    b = n(32, 4)
    f = basis(a, b)
    y = n(8, 32, 4) @ n(8, 4, 32)
    if kind == "mixed":
        t = g.uniform(-1, 1, 4)
        y[::2] = np.einsum("ni,ijk->njk", np.c_[np.cos(t), np.sin(t)], f)
    noisy = y + g.normal(0, 0.01, y.shape)
    x = g.normal(size=(8, 512, 32)).astype("f")
    for m in ["bank", "angle", "fixed", "hyper", "linear", "mirror"]:
        blob = m.encode().ljust(128) + base.astype("<f4").tobytes()
        if m != "bank":
            blob += np.r_[a.ravel(), b.ravel()].astype("<f4").tobytes()
        private = 0
        for j in range(8):
            start = time.perf_counter()
            r = encode(m, j, noisy[j], f)
            blob += r
            fit = time.perf_counter() - start
            private += int(r[:1] == b"P")
            start = time.perf_counter()
            w = decode(blob)
            pred = x[: j + 1] @ w.transpose(0, 2, 1)
            wall = time.perf_counter() - start
            assert np.array_equal(w, decode(bytes(bytearray(blob))))
            if j:
                assert np.array_equal(w[:-1], old)
            old = w
            err = np.mean(
                (pred - x[: j + 1] @ (base + y[: j + 1]).transpose(0, 2, 1)) ** 2,
                (1, 2),
            )
            yield dict(
                seed=seed,
                kind=kind,
                mode=m,
                tasks=j + 1,
                private=private,
                mse=err.mean(),
                worst=err.max(),
                bytes=len(blob),
                adapter=len(blob) - 4096,
                fit_s=fit,
                eval_s=wall,
                updates=0,
                macs=1024,
                sha=hashlib.sha256(blob).hexdigest(),
            )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for s in protocol[stage]["worlds_or_seeds"]
        for k in ["mixed", "private"]
        for r in world(s, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for k in ["mixed", "private"]:
        for m in dict.fromkeys(r["mode"] for r in rows):
            print(
                k,
                m,
                np.mean(
                    [
                        [r[h] for h in ["mse", "adapter", "eval_s"]]
                        for r in rows
                        if r["tasks"] == 8 and r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
