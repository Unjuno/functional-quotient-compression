import numpy as np
import json, sys, csv, time, hashlib
from pathlib import Path


def rotate(x, a, b):
    u, v = x[..., ::2], x[..., 1::2]
    y = u * a - v * b
    return np.stack([y, u * b + v * a], -1).reshape(*y.shape[:-1], 128)


def export(m, w, a):
    if m == "planar":
        ix = np.r_[0:128:2, 1:128:2]
        w = np.stack([w[0], w[1][:, ix], w[2][ix]])
    if m == "full":
        w = np.concatenate([w[:1], rotate(w[1], np.cos(a), np.sin(a)), w[-1:]])
    return (
        json.dumps([m, 8, 128]).encode().ljust(128)
        + w.tobytes()
        + (b"" if m == "full" else a.tobytes())
    )


def load(buf):
    m, n, d = json.loads(buf[:128])
    z = np.frombuffer(buf, "<f4", offset=128)
    if m == "full":
        w = z.reshape(n + 2, d, d)
    else:
        w = z[: 3 * d * d].reshape(3, d, d)
        a = z[3 * d * d :].reshape(n, 1, d // 2)
        c, s = np.cos(a), np.sin(a)

    def relu(x):
        return np.maximum(x, 0)

    def run(x):
        h = relu(x @ w[0])
        if m == "full":
            return relu(h @ w[1:-1]) @ w[-1]
        h = h @ w[1]
        if m == "planar":
            u, v = h[:, :64], h[:, 64:]
            return (
                relu(np.stack([u * c - v * s, u * s + v * c], -2).reshape(n, len(x), d))
                @ w[-1]
            )
        if m == "interleaved":
            return relu(rotate(h, c, s)) @ w[-1]
        return (relu(rotate(h, c, s)).reshape(-1, d) @ w[-1]).reshape(n, len(x), d)

    return run


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = (g.normal(size=(3, 128, 128)) / 128**0.5).astype("f")
    a = g.uniform(-1, 1, (8, 1, 64)).astype("f")
    x = g.normal(size=(256 if kind == "aligned" else 1, 128)).astype("f")
    fs = []
    rows = []
    for m in ["full", "planar", "interleaved", "pack"]:
        b = export(m, w, a)
        f = load(b)
        fs.append(f)
        y = f(x)
        if m == "full":
            target = y
        np.testing.assert_equal(y, load(bytes(bytearray(b)))(x))
        rows.append(
            dict(
                seed=seed,
                kind=kind,
                mode=m,
                nmse=float(((y - target) ** 2).sum() / (target**2).sum()),
                model=len(b),
                cache=0 if m == "full" else 4096,
                dense_macs=x.size
                * 128
                * dict(full=17, planar=10, interleaved=10, pack=10)[m],
                updates=0,
                sha=hashlib.sha256(b).hexdigest(),
            )
        )
    times = np.zeros((56, 4))
    for j in range(len(times)):
        for k in g.permutation(4):
            start = time.perf_counter_ns()
            fs[k](x)
            times[j, k] = time.perf_counter_ns() - start
    for r, col in zip(rows, times[5:].T):
        wall = float(np.median(col) * 1e-9)
        yield dict(**r, eval_s=wall, output_Bps=y.nbytes / wall)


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
        if r["mode"] == "interleaved":
            print(r)
