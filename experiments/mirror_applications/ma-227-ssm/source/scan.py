import numpy as np, sys, json, csv, time, hashlib
from pathlib import Path


def export(m, w, freq):
    varying, common = w
    a = [varying if m == "full" else varying[:1], common]
    if m == "gain":
        a.append((varying - varying[0]).mean(-1, keepdims=True))
    if m in ("mirror", "fold"):
        a.append(
            (varying * varying[0]).sum(-1, keepdims=True) / (varying[0] ** 2).sum()
        )
    h = json.dumps([m, freq, [v.shape for v in a]]).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(v.astype("<f4").tobytes() for v in a)


def load(buf):
    m, freq, sh = json.loads(buf[:128])
    z = np.frombuffer(buf, "<f4", offset=128)
    a = [
        v.reshape(s)
        for v, s in zip(np.split(z, np.cumsum([np.prod(s) for s in sh])[:-1]), sh)
    ]

    def coeff():
        v = a[0]
        if m == "gain":
            v = v + a[2]
        if m in ("mirror", "fold"):
            v = v * a[2]
        omega, rate = (v, a[1]) if freq else (a[1], v)
        return np.cos(omega), np.sin(omega), np.exp(-np.maximum(rate, 0.001))

    stored = coeff() if m == "fold" else None

    def scan(x):
        h = np.zeros((1 if m == "tied" else 4, 32, 32), "f")
        out = []
        for t in x:
            c, s, d = stored or coeff()
            u, v = h[..., ::2], h[..., 1::2]
            r = np.empty_like(h)
            r[..., ::2] = d * (u * c - v * s)
            r[..., 1::2] = d * (u * s + v * c)
            h = r + t
            out.append(np.broadcast_to(h, (4, 32, 32)))
        return np.stack(out), h

    return scan, sum(k.nbytes for k in stored or ())


def run(seed, kind, dyn):
    g = np.random.default_rng(seed)
    freq = g.uniform(0.05, 1.4, (4, 1, 16)).astype("f")
    rate = np.exp(g.uniform(np.log(0.01), np.log(0.4), (4, 1, 16))).astype("f")
    varying, common = (freq, rate[:1]) if dyn else (rate, freq[:1])
    if kind == "aligned":
        varying[:] = varying[:1] * np.array([1, 0.4, 1.5, 2], "f")[:, None, None]
    w = varying, common
    x = g.normal(size=(64, 32, 32)).astype("f")
    for m in ["full", "tied", "gain", "mirror", "fold"]:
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
            dense_macs=0,
            scalar_mults=2048 * roles * 96,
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
        for r in run(seed, k, p["title"] == "frequency")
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
