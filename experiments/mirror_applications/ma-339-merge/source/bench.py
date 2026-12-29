import numpy as np, json, statistics, hashlib, time, sys, csv
from scipy.optimize import linear_sum_assignment
from pathlib import Path


def align(base, w):
    return np.stack(
        [a[linear_sum_assignment(((base[:, None] - a) ** 2).sum(-1))[1]] for a in w]
    )


def encode(m, w, base):
    if m not in ("raw", "full", "unaligned"):
        w = align(base, w)
    mean = w.mean(0)
    d = w - mean
    if m == "full":
        parts = [w]
    elif m in ("raw", "mean"):
        parts = [mean]
    elif m == "ties":
        z = w - base
        z = np.where(
            abs(z) >= np.sort(abs(z.reshape(8, -1)))[:, -154, None, None], z, 0
        )
        keep = z * np.sign(z.sum(0)) > 0
        parts = [base + (keep * z).sum(0) / keep.sum(0).clip(1)]
    elif m in ("one", "three"):
        k = 1 if m == "one" else 3
        u, s, v = np.linalg.svd(d, full_matrices=False)
        parts = [mean, u[:, :, :k] * s[:, None, :k], v[:, :k]]
    else:
        u, s, v = np.linalg.svd(d.reshape(8, -1), full_matrices=False)
        parts = [mean, u[:, :2] * s[:2], v[:2]]
    return json.dumps([m, [a.shape for a in parts]]).encode().ljust(128) + b"".join(
        a.astype("<f4").tobytes() for a in parts
    )


def decode(b):
    m, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for shape in shapes:
        a = np.frombuffer(b, "<f4", int(np.prod(shape)), i).reshape(shape)
        i += a.nbytes
        parts.append(a)
    assert i == len(b)
    if len(parts) == 1:
        return np.broadcast_to(parts[0], (8, 32, 24))
    return parts[0] + (parts[1] @ parts[2]).reshape(8, 32, 24)


def forward(x, w):
    return np.maximum(x @ w[:, :, :16].transpose(0, 2, 1), 0) @ w[:, :, 16:]


def run(seed, kind):
    rand = np.random.default_rng(seed)
    base = rand.normal(0, 0.2, (32, 24))
    d = rand.normal(size=(8, 2)) @ rand.normal(0, 0.05, (2, 768))
    w = base + (
        d.reshape(8, 32, 24) + rand.normal(0, 0.01, (8, 32, 24))
        if kind == "aligned"
        else rand.normal(0, 0.08, (8, 32, 24))
    )
    w = np.stack([rand.permutation(a) for a in w]).astype("f")
    base = base.astype("f")
    x = rand.normal(size=(512, 16)).astype("f")
    y = forward(x, w)
    for m in ["full", "raw", "mean", "ties", "one", "three", "unaligned", "mirror"]:
        start = time.perf_counter()
        b = encode(m, w, base)
        enc = time.perf_counter() - start
        times = []
        for _ in range(24):
            start = time.perf_counter()
            pred = forward(x, decode(b))
            times.append(time.perf_counter() - start)
        err = ((y - pred) ** 2).sum((1, 2)) / (y**2).sum((1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=float(err.mean()),
            worst=float(err.max()),
            tasks=err.tolist(),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            encode_s=enc,
            eval_s=statistics.median(times[3:]),
            mac=8 * 512 * 768,
            assembly_macs=8
            * 768
            * dict(mirror=2, unaligned=2, one=1, three=3).get(m, 0),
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
