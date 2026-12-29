import numpy as np, sys, json, csv, time, hashlib
from pathlib import Path


def export(m):
    d = np.array([0.3, 0.97])
    a = np.array([1, 0.75, 0.25, 0])
    b = np.stack([a, 1 - a], 1)
    if m in ("short", "long", "mid"):
        r = dict(short=0.3, long=0.97, mid=0.635)[m]
        impulse = lambda k: (1 - k) * k ** np.arange(64)
        h = impulse(r)
        a = b @ impulse(d[:, None]) @ h / (h @ h)
        d = np.array([r])
    if m == "basis":
        a = b
    return (
        json.dumps([m, len(d)]).encode().ljust(128)
        + np.r_[d, a.flatten()].astype("<f4").tobytes()
    )


def load(buf):
    m, n = json.loads(buf[:128])
    z = np.frombuffer(buf, "<f4", offset=128)
    d = z[:n, None, None, None]
    a = z[n:].reshape(4, -1)

    def scan(x):
        h = np.zeros((n, 4 if m == "full" else 1, 32, 32), "f")
        out = []
        for t in x:
            h = d * h + (1 - d) * (t if m == "full" else t.mean(0, keepdims=True))
            y = a[:, 0, None, None] * h[0]
            if n == 2:
                y += (
                    a[:, 1, None, None] if m == "basis" else 1 - a[:, 0, None, None]
                ) * h[1]
            out.append(y)
        return np.stack(out), h

    return scan, 0


def run(seed, kind, dyn):
    x = np.random.default_rng(seed).normal(size=(64, 4, 32, 32)).astype("f")
    if kind == "aligned":
        x[:, 1:] = x[:, :1]
    for m in ["full", "basis", "short", "long", "mid", "mirror"]:
        buf = export(m)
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
            scalar_mults=64 * (2 * h.size + len(h) * 4096),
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
