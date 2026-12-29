import numpy as np, json, time, hashlib, sys, csv
from pathlib import Path
from scipy.special import log_softmax

p = json.loads(Path("PROTOCOL.json").read_text())
modes = ["standard", "reset", "phase", "mask", "mirror"]
base = 10000.0 ** (-np.arange(8) / 8)


def fit(m, d):
    return [] if m == "standard" else [np.array([d], dtype="<u2")]


def angles(m, a, n):
    j = np.arange(n)
    after = j >= int(a[0][0]) if a else False
    if m in ("reset", "mirror"):
        j = j - after * int(a[0][0])
    w = j[:, None] * base
    if m in ("phase", "mirror"):
        w += after[:, None] * np.pi
    return np.broadcast_to(w, (4, n, 8))


def pack(m, a):
    return json.dumps([m, 10000, 4, 16, [v.shape for v in a]]).encode().ljust(
        128
    ) + b"".join(v.astype("<u2").tobytes() for v in a)


def unpack(blob):
    m, b, h, d, sh = json.loads(blob[:128])
    assert (b, h, d) == (10000, 4, 16)
    i = 128
    a = []
    for shape in sh:
        x = np.frombuffer(blob, "<u2", np.prod(shape), i).reshape(shape)
        a.append(x)
        i += x.nbytes
    assert i == len(blob)
    return m, a


def logits(m, a, q, k):
    w = angles(m, a, k.shape[2])
    phase = np.exp(1j * (w - w[:, -1:])).astype("complex64")
    out = ((k * phase) @ q.conj().swapaxes(-1, -2)).real[..., 0] / 4
    if m == "mask":
        out[..., : int(a[0][0])] = -np.inf
    return out


def world(seed, kind):
    g = np.random.default_rng(seed)
    normal = lambda n: g.normal(size=(64, 4, n, 16)).astype("f").view("complex64")
    for n in [64, 512]:
        d = n // 2 if kind == "aligned" else int(g.integers(n // 4, 3 * n // 4 + 1))
        q, k = normal(1), normal(n)
        target = log_softmax(logits("mask", fit("mask", d), q, k).astype(float), -1)
        target = target[..., d:]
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
            leak = np.exp(log[..., :d]).sum(-1).mean()
            log = log[..., d:]
            yield dict(
                split=d,
                leak=leak,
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
