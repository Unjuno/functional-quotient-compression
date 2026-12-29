import numpy as np, sys, json, csv, time, hashlib
from pathlib import Path


def rotate(x, a):
    u, v = x[..., ::2], x[..., 1::2]
    c, s = np.cos(a), np.sin(a)
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(len(a), -1, 32)


def export(m, w, dyn):
    a = [w if m == "full" else w[:1]]
    if m in ("mirror", "fold", "gain"):
        u, v = w[0, :, ::2], w[0, :, 1::2]
        x, y = w[:, :, ::2], w[:, :, 1::2]
        dot = (u * x + v * y).sum(1, keepdims=True)
        cross = (u * y - v * x).sum(1, keepdims=True)
        a.append(
            dot / (u * u + v * v).sum(0) if m == "gain" else np.arctan2(cross, dot)
        )
    if m == "rank":
        u, d, v = np.linalg.svd(w - w[0])
        a.extend([u[:, :, :1] * d[:, None, :1], v[:, :1]])
    h = json.dumps([m, dyn and True, [v.shape for v in a]]).encode()
    assert len(h) <= 192
    return h.ljust(192) + b"".join(v.astype("<f4").tobytes() for v in a)


def load(buf):
    m, dyn, sh = json.loads(buf[:192])
    z = np.frombuffer(buf, "<f4", offset=192)
    a = [
        v.reshape(s)
        for v, s in zip(np.split(z, np.cumsum([np.prod(s) for s in sh])[:-1]), sh)
    ]
    mat = a[0]
    cache = 0
    if m == "fold":
        mat = rotate(mat, a[1])
        cache = mat.nbytes
    if m == "rank":
        mat = mat + a[1] @ a[2]
        mat *= np.minimum(1, 0.95 / np.linalg.norm(mat, 2, axis=(1, 2)))[:, None, None]
        cache = mat.nbytes

    def scan(x):
        h = np.zeros((1 if m == "tied" else 4, 32, 32), "f")
        out = []
        for t in x:
            h = h @ mat
            if m == "mirror":
                h = rotate(h, a[1])
            if m == "gain":
                h = h * np.repeat(a[1], 2, -1)
            h = h + t
            out.append(np.broadcast_to(h, (4, 32, 32)))
        return np.stack(out), h

    return scan, cache


def run(seed, kind, dyn):
    g = np.random.default_rng(seed)
    w = (0.95 * np.linalg.qr(g.normal(size=(4, 32, 32)))[0]).astype("f")
    angles = g.uniform(-1, 1, (4, 1, 16)).astype("f")
    if kind == "aligned":
        w = rotate(w[:1], angles)
    x = g.normal(size=(64, 32, 32)).astype("f")
    for m in ["full", "tied", "rank", "gain", "mirror", "fold"]:
        buf = export(m, w, dyn)
        scan, cache = load(buf)
        pred, h = scan(x)
        if m == "full":
            target = pred
        replay, h2 = load(bytes(bytearray(buf)))[0](x)
        np.testing.assert_equal(pred, replay)
        np.testing.assert_equal(h, h2)
        start = time.perf_counter()
        for _ in range(20):
            scan(x)
        wall = (time.perf_counter() - start) / 20
        err = ((pred - target) ** 2).sum((0, 2, 3)) / (target**2).sum((0, 2, 3))
        state = len(h.tobytes())
        roles = 1 if m == "tied" else 4
        mac = 1024 * roles
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=float(err.mean()),
            worst=float(err.max()),
            model=len(buf),
            state=state,
            cache=cache,
            eval_s=wall,
            state_Bps=128 * state / wall,
            dense_macs=2048 * mac,
            updates=0,
            sha=hashlib.sha256(buf).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    p = json.loads(Path("PROTOCOL.json").read_text())
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ("aligned", "private")
        for r in run(seed, k, p["title"] == "selective")
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        if r["mode"] == "mirror":
            print(r)
