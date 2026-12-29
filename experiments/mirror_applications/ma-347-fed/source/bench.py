import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def keys(seed):
    return (
        2 * np.random.default_rng(seed).integers(2, size=(3, 64, 8, 32), dtype=np.int8)
        - 1
    ).astype("<f4")


def nearest(x, p):
    return (np.square(p).sum(1) - 2 * x @ p.T).argmin(1)


def encode(m, x, p, w):
    h = json.dumps([m, 512, 32, 8, 16, 347, "contiguous"]).encode().ljust(128)
    if m == "fp32":
        parts = [x]
    elif m == "fp16":
        parts = [x.astype("<f2")]
    elif m == "int8":
        scale = np.abs(x).max(1, keepdims=True).clip(1e-12) / 127
        parts = [scale, (x / scale).round().astype("i1")]
    elif m == "index":
        parts = [p, nearest(x, p).astype("u1")]
    else:
        parts = [(keys(347) * x.reshape(64, 8, 32)).sum(2)]
        if m == "mirror":
            parts.append(p)
    return h + w.tobytes() + b"".join(a.tobytes() for a in parts)


def decode(b):
    m, n, d, k, r, seed, _ = json.loads(b[:128])
    w = np.frombuffer(b, "<f4", d * k, 128).reshape(d, k)
    i = 128 + w.nbytes
    if m in ["fp32", "fp16"]:
        x = (
            np.frombuffer(b, "<f4" if m == "fp32" else "<f2", offset=i)
            .reshape(n, d)
            .astype("f", copy=False)
        )
    elif m == "int8":
        scale = np.frombuffer(b, "<f4", n, i)
        x = scale[:, None] * np.frombuffer(b, "i1", offset=i + scale.nbytes).reshape(
            n, d
        )
    elif m == "index":
        p = np.frombuffer(b, "<f4", r * d, i).reshape(r, d)
        x = p[np.frombuffer(b, "u1", offset=i + p.nbytes)]
    else:
        bank = np.frombuffer(b, "<f4", 3 * 64 * d, i).reshape(3, 64, 1, d)
        x = (bank * keys(seed)).mean(0).reshape(n, d)
        if m == "mirror":
            p = np.frombuffer(b, "<f4", offset=i + bank.nbytes).reshape(r, d)
            x = p[nearest(x, p)]
    return x, x @ w


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def normal(*s):
        return rng.standard_normal(s).astype("<f4")

    p = normal(16, 32)
    w = normal(32, 8) / 32**0.5
    x = (
        p[rng.integers(16, size=512)] + 0.05 * normal(512, 32)
        if kind == "aligned"
        else normal(512, 32)
    )
    y = x @ w

    def err(a, b):
        return float(np.square(a - b).sum() / np.square(b).sum())

    for m in ["fp32", "fp16", "int8", "index", "raw", "mirror"]:
        start = time.perf_counter()
        b = encode(m, x, p, w)
        enc = time.perf_counter() - start
        times = []
        for _ in range(24):
            start = time.perf_counter()
            z, out = decode(b)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err(out, y),
            code_error=err(z, x),
            recovery=float((nearest(z, p) == nearest(x, p)).mean()),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            encode_s=enc,
            eval_s=statistics.median(times[3:]),
            clients=512,
            mac=512 * 32 * (8 + 16 * (m == "mirror")),
            sign_products=3 * 512 * 32 if m in ["raw", "mirror"] else 0,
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
