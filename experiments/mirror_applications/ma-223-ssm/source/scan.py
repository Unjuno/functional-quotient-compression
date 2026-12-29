import numpy as np, sys, json, csv, time, hashlib
from pathlib import Path


def rotate(x, a):
    u, v = x[..., ::2], x[..., 1::2]
    c, s = np.cos(a), np.sin(a)
    return np.stack([u * c - v * s, u * s + v * c], -1).reshape(len(a), -1, 32)


def export(m, w, dyn):
    decay, b, c, angles = w
    if m == "full":
        b = rotate(b, angles)
    if m == "heads":
        c = rotate(c.transpose(0, 2, 1), -angles).transpose(0, 2, 1)
    a = [decay, b, c]
    if m in ("mirror", "separate", "gain"):
        a.append(np.cos(angles) if m == "gain" else angles)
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

    def scan(x):
        separate = m in ("full", "separate")
        h = np.zeros((4 if separate else 1, 32, 32), "f")
        out = []
        for t in x:
            drive = (t if separate else t.mean(0, keepdims=True)) @ b
            if m == "separate":
                drive = rotate(drive, a[-1])
            h = h * decay + drive
            r = rotate(h, a[-1]) if m == "mirror" else h
            if m == "gain":
                r = h * np.repeat(a[-1], 2, -1)
            out.append(np.broadcast_to(r @ c, (4, 32, 8)))
        return np.stack(out), h

    return scan, cache


def run(seed, kind, dyn):
    g = np.random.default_rng(seed)
    decay = np.repeat(g.uniform(0.6, 0.98, (1, 1, 16)).astype("f"), 2, -1)
    b = (g.normal(size=(1, 16, 32)) / 4).astype("f")
    c = (g.normal(size=(1, 32, 8)) / np.sqrt(32)).astype("f")
    angles = g.uniform(-1, 1, (4, 1, 16)).astype("f")
    x = g.normal(size=(64, 4, 32, 16)).astype("f")
    if kind == "aligned":
        x[:, 1:] = x[:, :1]
    w = decay, b, c, angles
    for m in ["full", "separate", "heads", "tied", "gain", "mirror"]:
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
        mac = 512 * len(h) + 256 * roles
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
