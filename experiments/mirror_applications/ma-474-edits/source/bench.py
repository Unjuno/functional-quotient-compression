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


def masks():
    t = np.indices((32, 16)).sum(0) % 8
    return t >= 3, (t == 1) | (t == 2), t == 0


def fit(m, b, y, seen, protect):
    i, j = np.where(seen)
    if m == "table":
        return pack(m, [32, 16, 8, 3], [b, y])
    design = np.column_stack([np.eye(32)[i], np.eye(16)[j]])
    z = np.linalg.lstsq(design, y if m == "add" else np.log(y), rcond=None)[0]
    if m != "add":
        z = np.exp(z)
    parts = [b, z[:32], z[32:]]
    if m in ["mirror", "masked"]:
        r = y - z[i] * z[32 + j]
        idx = np.argsort(np.linalg.norm(r, axis=1))[-8:]
        parts.extend([16 * i[idx] + j[idx], r[idx]])
    return pack(m, [32, 16], parts) + (
        np.packbits(protect).tobytes() if m == "masked" else b""
    )


def decode(buf):
    mask = json.loads(buf[:128])[0] == "masked"
    m, _, p = load(buf[:-64] if mask else buf)
    if m == "table":
        z = np.zeros((32, 16, 4), "f")
        z[masks()[0]] = p[1]
    else:
        z = p[1][:, None] + p[2] if m == "add" else p[1][:, None] * p[2]
        if len(p) == 5:
            z.reshape(-1, 4)[p[3].astype(int)] += p[4]
        if mask:
            z.reshape(-1, 4)[
                np.unpackbits(np.frombuffer(buf[-64:], "u1")).astype(bool)
            ] = 0
    return z @ p[0].T


def run(seed, kind):
    g = np.random.default_rng(seed)
    b = np.linalg.qr(g.normal(size=(16, 4)))[0]
    seen, held, protected = masks()
    z = g.lognormal(0, 0.5, (32, 1, 4)) * g.lognormal(0, 0.5, (16, 4))
    if kind == "stress":
        z = g.lognormal(0, 0.7, z.shape)
    z[protected] = 0
    idx = g.choice(np.flatnonzero(seen), 8, replace=False)
    z.reshape(-1, 4)[idx] *= g.lognormal(0, 1, (8, 4))
    y = z @ b.T
    for m in ["table", "add", "product", "mirror", "masked"]:
        t = time.perf_counter()
        buf = fit(m, b, y[seen] @ b, seen, protected)
        fit_s = time.perf_counter() - t
        err = (decode(buf) - y) ** 2
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(buf)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err[held].mean(),
            spill=err[protected].mean(),
            known=err[seen].mean(),
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit_s,
            mac=512 * 64,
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
