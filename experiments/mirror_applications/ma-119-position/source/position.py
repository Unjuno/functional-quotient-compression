import numpy as np, json, time, hashlib, sys, csv
from pathlib import Path
from scipy.special import log_softmax

p = json.loads(Path("PROTOCOL.json").read_text())
modes = ["standard", "local", "piecewise", "full", "mirror"]
base = 10000.0 ** (-np.arange(8) / 8)


def fit(m, d):
    if m in ("standard", "local"):
        return []
    return [d if m == "full" else d.mean(1, keepdims=True)]


def angles(m, a, n):
    r = np.arange(n)[None, :, None] - n + 1
    clip = np.maximum(r, -32)
    if m == "standard":
        return np.broadcast_to((r + n - 1) * base, (4, n, 8))
    if m == "local":
        return np.broadcast_to(clip * base, (4, n, 8))
    slope = a[0][:, None, :].astype(float)
    if m == "mirror":
        return ((1 - slope) * clip + slope * r) * base
    return (clip + np.minimum(r + 32, 0) * slope) * base


def pack(m, a):
    return json.dumps([m, 10000, 4, 16, 32, [v.shape for v in a]]).encode().ljust(
        128
    ) + b"".join(v.astype("<f4").tobytes() for v in a)


def unpack(blob):
    m, b, h, d, window, sh = json.loads(blob[:128])
    assert window == 32 and (b, h, d) == (10000, 4, 16)
    i = 128
    a = []
    for shape in sh:
        x = np.frombuffer(blob, "<f4", np.prod(shape), i).reshape(shape)
        a.append(x)
        i += x.nbytes
    assert i == len(blob)
    return m, a


def logits(m, a, q, k):
    w = angles(m, a, k.shape[2])
    phase = np.exp(1j * (w - w[:, -1:])).astype("complex64")
    return ((k * phase) @ q.conj().swapaxes(-1, -2)).real[..., 0] / 4


def world(seed, kind):
    g = np.random.default_rng(seed)
    rand = lambda *s: g.uniform(-1, 1, s).astype("f")
    d = 0.5 + 0.4 * (rand(4, 1).repeat(8, 1) if kind == "aligned" else rand(4, 8))
    normal = lambda n: g.normal(size=(64, 4, n, 16)).astype("f").view("complex64")
    for n in [64, 512]:
        q, k = normal(1), normal(n)
        target = log_softmax(logits("full", [d], q, k).astype(float), -1)
        pr = np.exp(target)
        for m in modes:
            start = time.perf_counter()
            a = fit(m, d)
            blob = pack(m, a)
            args = unpack(blob)
            prep = time.perf_counter() - start
            y = logits(*args, q, k)
            np.testing.assert_array_equal(y, logits(m, a, q, k))
            start = time.perf_counter()
            for _ in range(10):
                logits(*args, q, k)
            wall = (time.perf_counter() - start) / 10
            log = log_softmax(y.astype(float), -1)
            yield dict(
                seed=seed,
                kind=kind,
                length=n,
                mode=m,
                nll=-(pr * log).sum(-1).mean(),
                excess=(pr * (target - log)).sum(-1).mean(),
                model=len(blob),
                eval_s=wall,
                fit_s=prep,
                macs=4 * n * 64,
                updates=0,
                sha=hashlib.sha256(blob).hexdigest(),
            )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for seed in json.load(open("PROTOCOL.json"))[stage]["worlds_or_seeds"]
        for k in ("aligned", "private")
        for r in world(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r["kind"], r["mode"], r["excess"], r["model"])
