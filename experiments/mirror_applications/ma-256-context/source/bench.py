import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def code(m, n, seed):
    i = np.arange(n)[:, None]
    j = np.arange(8)[None, :]
    if m == "random":
        return np.exp(2j * np.pi * np.random.default_rng(seed).random((n, 128))).astype(
            "complex64"
        )
    if m == "walsh":
        a = np.ones((1, 1))
        for _ in range(3):
            a = np.block([[a, a], [a, -a]])
        return a[i % 8].reshape(n, 8).repeat(16, 1).astype("f")
    return np.exp(2j * np.pi * i * j / 8).repeat(16, 1).astype("complex64")


def dump(m, w, seed):
    h = json.dumps([m, len(w), seed, 128, 16]).encode().ljust(128)
    if m != "independent":
        w = (code(m, len(w), seed)[:, :, None] * w).sum(0)
    return h + w.tobytes()


def load(b):
    m, n, seed, d, o = json.loads(b[:128])
    if m == "independent":
        w = np.frombuffer(b, "<f4", offset=128).reshape(n, d, o)
        return lambda x: x @ w
    a = code(m, n, seed).conj()
    w = np.frombuffer(b, a.dtype, offset=128).reshape(d, o)
    return lambda x: ((x * a[:, None]) @ w).real.copy()


def run(seed, kind):
    g = np.random.default_rng(seed)
    base = np.tile(g.normal(size=(16, 16, 16)), (1, 8, 1))
    noise = g.normal(size=base.shape)
    w = ((base + 0.1 * noise if kind == "aligned" else noise) / 128**0.5).astype("f")
    x = g.normal(size=(16, 128, 128)).astype("f")
    for n in (1, 2, 4, 8, 16):
        target = x[:n] @ w[:n]
        for m in ["independent", "random", "walsh", "fourier"]:
            b = dump(m, w[:n], seed + 1000)
            f = load(b)
            y = f(x[:n])
            np.testing.assert_equal(y, load(bytes(bytearray(b)))(x[:n]))
            times = []
            for _ in range(34):
                start = time.perf_counter_ns()
                f(x[:n])
                times.append(time.perf_counter_ns() - start)
            a = code(m, n, seed + 1000) if m != "independent" else None
            yield dict(
                seed=seed,
                kind=kind,
                n=n,
                mode=m,
                nmse=float(((y - target) ** 2).sum() / (target**2).sum()),
                model=len(b),
                cache=0 if a is None else a.nbytes,
                sha=hashlib.sha256(b).hexdigest(),
                updates=0,
                eval_s=statistics.median(times[3:]) * 1e-9,
                examples=n * 128,
                real_mac_proxy=n
                * 128
                * 128
                * 16
                * (4 if m in ["random", "fourier"] else 1),
                composition=None
                if n < 3 or a is None
                else float(abs(a[1] * a[1] - a[2]).mean()),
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
        if r["mode"] == "fourier":
            print(r)
