import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def pack(m, ids, p):
    h = json.dumps([m, ids, [a.shape for a in p]], separators=(",", ":")).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(a.astype("<f4").tobytes() for a in p)


def load(b):
    m, ids, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for shape in shapes:
        a = np.frombuffer(b, "<f4", int(np.prod(shape)), i).reshape(shape)
        parts.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, ids, parts


def basis(f, r, n):
    t = np.arange(n)[:, None]
    return np.cos(t * f[..., None, :]) * np.exp(-t * r[..., None, :])


def groups(m):
    i = np.arange(32)
    return (
        i // 8
        if m == "mirror"
        else i % 4
        if m == "interleaved"
        else i * 0
        if m == "scalar"
        else i
    )


def decode(b):
    m, (n,), [f, r, z] = load(b)
    a = basis(f, r, n)
    if m == "independent":
        return (a @ z[..., None])[..., 0]
    return z[:, groups(m)] @ a.T


def run(seed, kind):
    g = np.random.default_rng(seed)
    f = np.linspace(0.04, 2.95, 32) + g.uniform(-0.01, 0.01, 32)
    r = np.exp(-g.uniform(np.log(500), np.log(4000), 32))
    a = basis(f, r, 2048)
    z = g.normal(size=(8, 32)) / np.sqrt(32)
    if kind == "aligned":
        z = z[:, groups("mirror")]
    y = z @ a.T
    train = y[:, :256] + g.normal(0, 0.01, (8, 256))
    norm = np.linalg.norm
    for m in ["scalar", "interleaved", "full", "independent", "mirror"]:
        t = time.perf_counter()
        idx = groups(m)
        design = a[:256] @ np.eye(idx.max() + 1)[idx]
        w = np.linalg.lstsq(design, train.T, rcond=None)[0].T
        parts = [np.tile(v, (8, 1)) for v in (f, r)] if m == "independent" else [f, r]
        b = pack(m, [2048], parts + [w])
        fit_s = time.perf_counter() - t
        x = decode(b)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(b)
            ts.append(time.perf_counter() - t)
        spectrum = lambda v: abs(np.fft.rfft(v))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=norm((x - y)[:, 256:]) / norm(y[:, 256:]),
            spectral=norm(spectrum(x) - spectrum(y)) / norm(spectrum(y)),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit_s,
            mac=8 * 2048 * 32,
            pole_samples=2048 * 32 * (8 if m == "independent" else 1),
        )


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
        if r["mode"] == "mirror":
            print(r)
