import numpy as np, json, time, csv, statistics, sys, hashlib, torch as t
from pathlib import Path

t.set_num_threads(1)


def code(m, n, seed):
    z = (
        np.arange(n)[:, None] * np.arange(8) / 8
        if m == "fourier"
        else np.random.default_rng(seed).random((n, 8))
    )
    return np.exp(2j * np.pi * z).astype("complex64")[:, :, None, None]


def base(seed):
    return np.random.default_rng(seed).normal(size=(64, 4)).astype("f")


def mat(w):
    a = w.reshape(len(w), 64, 4)
    return a[:, :, :2] @ a[:, :, 2:].transpose(0, 2, 1)


def dump(m, w, seed):
    n = len(w)
    h = json.dumps([m, n, seed, 64, 2, 8]).encode().ljust(128)
    if m == "vera":
        b = t.tensor(base(seed))
        target = t.tensor(mat(w))
        s = t.ones(n, 66, requires_grad=True)
        opt = t.optim.Adam([s], lr=0.05)
        for _ in range(150):
            opt.zero_grad()
            y = (b[:, :2] * s[:, None, :2]) @ b[:, 2:].T * s[:, None, 2:]
            (y - target).square().mean().backward()
            opt.step()
        w = s.detach().numpy()
    elif m == "mean":
        w = w.mean(1)
    elif m != "independent":
        w = (code(m, n, seed) * w).sum(0)
    return h + w.tobytes()


def load(b):
    m, n, seed, *_ = json.loads(b[:128])
    phase = m in ["fourier", "random"]
    z = np.frombuffer(b, "complex64" if phase else "f", offset=128)
    if m == "vera":
        a = base(seed)
        s = z.reshape(n, 66)
        return lambda x: ((x @ a[:, :2]) * s[:, None, :2]) @ a[:, 2:].T * s[:, None, 2:]
    if phase:
        c = code(m, n, seed).conj()

    def f(x):
        if m == "independent":
            a = z.reshape(n, 64, 4)
        else:
            u = (z.reshape(8, 8, 4) * c).mean(1).real if phase else z.reshape(n, 8, 4)
            a = np.tile(u, (1, 8, 1))
        return (x @ a[:, :, :2]) @ a[:, :, 2:].transpose(0, 2, 1)

    return f


def run(seed, kind):
    g = np.random.default_rng(seed)
    a = g.normal(size=(16, 1, 8, 4))
    e = g.normal(size=(16, 8, 8, 4))
    w = (a + 0.02 * e if kind == "aligned" else e).astype("f")
    x = g.normal(size=(16, 128, 64)).astype("f")
    for n in (2, 4, 8, 16):
        for m in ["independent", "mean", "random", "vera", "fourier"]:
            start = time.perf_counter()
            b = dump(m, w[:n], seed + 1000)
            train = time.perf_counter() - start
            f = load(b)
            y = f(x[:n])
            if m == "independent":
                target = y
            np.testing.assert_equal(y, load(bytes(bytearray(b)))(x[:n]))
            times = []
            for _ in range(34):
                start = time.perf_counter_ns()
                f(x[:n])
                times.append(time.perf_counter_ns() - start)
            yield dict(
                seed=seed,
                kind=kind,
                n=n,
                mode=m,
                nmse=float(((y - target) ** 2).sum() / (target**2).sum()),
                model=len(b),
                cache=1024
                if m == "vera"
                else 64 * n
                if m in ["random", "fourier"]
                else 0,
                sha=hashlib.sha256(b).hexdigest(),
                updates=150 if m == "vera" else 0,
                build_s=train,
                eval_s=statistics.median(times[3:]) * 1e-9,
                examples=n * 128,
                projection_mac=n * 128 * 256,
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
