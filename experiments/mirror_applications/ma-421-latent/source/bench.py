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


def basis(n, d):
    a = 2 * np.pi * np.arange(n)[:, None] * np.arange(1, d // 2 + 1) / n
    return np.column_stack([np.sin(a), np.cos(a)])


def decode(b, swap=False):
    m, (n, d), [z] = load(b)
    if swap and n == 32:
        z = z.copy()
        z[:, [0, 1]] = z[:, [1, 0]]
    return (z @ basis(n, d).T).reshape(32, 256)


def run(seed, kind):
    g = np.random.default_rng(seed)
    n, d = (32, 4) if kind == "aligned" else (256, 32)
    y = (g.normal(size=(32, 256 // n, d)) @ basis(n, d).T).reshape(32, 256) / np.sqrt(
        d / 2
    ) + g.normal(0, 0.03, (32, 256))
    for m, n, d in [
        ("global4", 256, 4),
        ("global32", 256, 32),
        ("global64", 256, 64),
        ("local2", 32, 2),
        ("mirror", 32, 4),
        ("local8", 32, 8),
    ]:
        t = time.perf_counter()
        z = y.reshape(32, -1, n)[:, :, ::2] @ np.linalg.pinv(basis(n, d)[::2]).T
        b = pack(m, [n, d], [z])
        fit = time.perf_counter() - t
        pred = decode(b)
        times = []
        for _ in range(21):
            t = time.perf_counter()
            decode(b)
            times.append(time.perf_counter() - t)
        row = dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=np.mean((pred[:, 1::2] - y[:, 1::2]) ** 2),
            model=len(b),
            bytes_per_signal=len(b) / 32,
            mac=8192 * d,
            sha=hashlib.sha256(b).hexdigest(),
            fit_s=fit,
            eval_s=statistics.median(times),
            spill=None,
            swap_mse=None,
        )
        if n == 32:
            a = decode(b, True)
            row.update(
                spill=np.max(abs(a[:, 64:] - pred[:, 64:])),
                swap_mse=np.mean(
                    (a[:, 1:64:2] - np.roll(y[:, :64], 32, axis=1)[:, 1::2]) ** 2
                ),
            )
        yield row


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
