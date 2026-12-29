import numpy as np, sys, json, csv, time, hashlib
from pathlib import Path


def rotate(x, a):
    u, v = x[..., ::2], x[..., 1::2]
    c, s = np.cos(a), np.sin(a)
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(len(a), -1, 32)


def export(m, w, dyn):
    decay, b, c, d = w
    n = 4 if m == "full" else 1
    a = [decay[:n], b[:n], c if m in ("full", "heads") else c[:1]]
    if dyn:
        a.append(d[:n])
    if m in ("mirror", "fold", "gain"):
        u, v = c[0, ::2], c[0, 1::2]
        x, y = c[:, ::2], c[:, 1::2]
        dot = (u * x + v * y).sum(-1)
        cross = (u * y - v * x).sum(-1)
        a.append(
            (dot / (u * u + v * v).sum(-1) if m == "gain" else np.arctan2(cross, dot))[
                :, None, :
            ]
        )
    if m == "rank":
        u, s, v = np.linalg.svd(c - c[0], full_matrices=False)
        a.extend([u[:, :, :1] * s[:, None, :1], v[:, :1]])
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
    decay, b, c = a[:3]
    cache = 0
    if m == "fold":
        c = rotate(c.transpose(0, 2, 1), a[-1]).transpose(0, 2, 1).copy()
        cache = c.nbytes
    if m == "rank":
        c = c + a[-2] @ a[-1]
        cache = c.nbytes

    def scan(x):
        h = np.zeros((len(b), x.shape[1], 32), "f")
        out = []
        for t in x:
            if dyn:
                step = np.logaddexp(0, t @ a[3])
                h = h * decay**step + step * (t @ b)
            else:
                h = h * decay + t @ b
            r = h
            if m == "mirror":
                r = rotate(h, -a[-1])
            if m == "gain":
                r = h * np.repeat(a[-1], 2, -1)
            y = (
                (r * (t @ c.transpose(0, 2, 1))).sum(-1, keepdims=True)
                if dyn
                else r @ c
            )
            out.append(np.broadcast_to(y, (4, *y.shape[1:])))
        return np.stack(out), h

    return scan, cache


def run(seed, kind, dyn):
    g = np.random.default_rng(seed)

    def matrix(r, k):
        return (g.normal(size=(4, r, k)) / np.sqrt(r)).astype("f")

    decay = g.uniform(0.6, 0.98, (4, 1, 32)).astype("f")
    b = matrix(16, 32)
    c = matrix(32, 16 if dyn else 8)
    d = matrix(16, 1)
    if dyn:
        c *= np.sqrt(2)
    angles = g.uniform(-1, 1, (4, 1, 16)).astype("f")
    if kind == "aligned":
        for v in (decay, b, d):
            v[1:] = v[0]
        c = rotate(c[:1].transpose(0, 2, 1), angles).transpose(0, 2, 1)
    x = g.normal(size=(64, 32, 16)).astype("f")
    w = decay, b, c, d
    for m in ["full", "heads", "tied", "gain", "rank", "mirror", "fold"]:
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
        mac = 512 * len(b[: len(h)]) + 256 * roles
        if dyn:
            mac = (
                528 * len(h)
                + 512 * (1 if m in ("tied", "gain", "mirror") else 4)
                + 32 * roles
            )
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
