import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path
import zlib


def export(m, w):
    q = (w + 8).astype("u1")
    tail = b""
    if m in ("rank1", "tied"):
        q = q[:1]
    if m == "rank1":
        u, d, v = np.linalg.svd(w[1:] - w[0])
        tail = np.stack([u[:, :, 0] * d[:, :1], v[:, 0]]).astype("<f4").tobytes()
    if m == "delta":
        q[1:] = (q[1:] - q[0]) % 16
    if m == "mirror":
        q[1:] ^= q[0]
    b = (q[..., ::2] + 16 * q[..., 1::2]).tobytes()
    if m in ("joint", "delta", "mirror"):
        b = zlib.compress(b, 9)
    return json.dumps([m, 64, 4, len(b)]).encode().ljust(128) + b + tail


def load(b):
    m, n, r, k = json.loads(b[:128])
    assert (n, r) == (64, 4)
    return m, (b[128 : 128 + k], b[128 + k :])


def decode(m, a):
    b, t = a
    if m in ("joint", "delta", "mirror"):
        b = zlib.decompress(b)
    z = np.frombuffer(b, "u1")
    q = np.stack([z % 16, z // 16], -1).reshape(-1, 64, 64)
    if m == "mirror":
        q[1:] ^= q[0]
    if m == "delta":
        q[1:] = (q[1:] + q[0]) % 16
    w = q.astype("f") - 8
    if m == "rank1":
        u, v = np.frombuffer(t, "<f4").reshape(2, 3, 64)
        return np.concatenate([w, w + u[:, :, None] * v[:, None, :]])
    return np.broadcast_to(w, (4, 64, 64))


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = g.integers(-8, 8, (4, 64, 64)).astype("f")
    mask = g.random(w[1:].shape) < 0.05
    if kind == "aligned":
        w[1:] = np.where(mask, w[1:], w[0])
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    for m in ["full", "tied", "joint", "delta", "rank1", "mirror"]:
        b = export(m, w)
        args = load(b)
        v = decode(*args)
        if m not in ("tied", "rank1"):
            np.testing.assert_equal(v, w)
        np.testing.assert_equal(v, decode(*load(bytes(bytearray(b)))))
        nmse = lambda a, b: (
            (np.square(a - b).sum((1, 2)) / np.square(a).sum((1, 2))).mean()
        ).item()
        start = time.perf_counter()
        for _ in range(100):
            decode(*args)
        dec = (time.perf_counter() - start) / 100
        start = time.perf_counter()
        for _ in range(100):
            x @ decode(*args)
        wall = (time.perf_counter() - start) / 100
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=nmse(y, x @ v),
            weight_nmse=nmse(w, v),
            model=len(b),
            decode_s=dec,
            eval_s=wall,
            macs=4 * 512 * 64 * 64,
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
        print(r["mode"], r["nmse"], r["model"])
