import numpy as np, json, zlib, time, statistics, sys, csv, hashlib, math
from pathlib import Path


def pack(ids):
    pool = list(range(64))
    n = 0
    for i in ids:
        d = pool.index(i)
        n = n * len(pool) + d
        pool.pop(d)
    return n.to_bytes(37, "little")


def unpack(b):
    n = int.from_bytes(b, "little")
    ds = []
    for i in range(1, 65):
        n, d = divmod(n, i)
        ds.append(d)
    pool = list(range(64))
    return [pool.pop(d) for d in reversed(ds)]


def encode(bank, m):
    h = json.dumps([m, 8, 64, 16, 8, "<f4"]).encode().ljust(128)
    if m == "raw":
        return h + bank.tobytes()
    if m == "zip":
        return h + zlib.compress(bank.tobytes(), 9)
    rows = [list(map(bytes, w)) for w in bank]
    base = rows[0] if m == "first" else sorted(rows[0])
    out = bytearray(h + b"".join(base))
    table = {v: i for i, v in enumerate(base)}
    for w in rows[int(m == "first") :]:
        if sorted(w) != sorted(base) or len(table) != 64:
            out.extend(b"R" + b"".join(w))
        else:
            ids = [table[v] for v in w]
            out.extend(b"P" + (pack(ids) if m == "factor" else bytes(ids)))
    return bytes(out)


def decode(b):
    m = json.loads(b[:128])[0]
    if m in ["raw", "zip"]:
        return (
            np.frombuffer(b[128:] if m == "raw" else zlib.decompress(b[128:]), "<f4")
            .reshape(8, 64, 24)
            .copy()
        )

    def read(i):
        return np.frombuffer(b, "<f4", 1536, i).reshape(64, 24)

    base = read(128)
    out = [base] if m == "first" else []
    i = 6272
    while i < len(b):
        tag = b[i]
        i += 1
        if tag == 82:
            out.append(read(i))
            i += 6144
        else:
            n = 37 if m == "factor" else 64
            ids = b[i : i + n]
            i += n
            out.append(base[unpack(ids) if m == "factor" else list(ids)])
    return np.stack(out)


def timed(fn):
    times = []
    for _ in range(24):
        start = time.perf_counter()
        v = fn()
        times.append(time.perf_counter() - start)
    return v, statistics.median(times[3:])


def run(seed, kind):
    rng = np.random.default_rng(seed)
    w = rng.standard_normal((64, 24)).astype("<f4") * 0.25
    bank = np.stack([rng.permutation(w) for _ in range(8)])
    if kind == "stress":
        bank[1:, 0, 0] += 0.001
    x = rng.standard_normal((256, 16)).astype("<f4")

    def forward(a):
        return np.maximum(x @ a[:, :, :16].transpose(0, 2, 1), 0) @ a[:, :, 16:]

    for m in ["raw", "zip", "first", "factor", "mirror"]:
        b, enc = timed(lambda: encode(bank, m))
        a, dec = timed(lambda: decode(b))
        y, ev = timed(lambda: forward(a))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            model=len(b),
            exact=a.tobytes() == bank.tobytes(),
            stable=b[128:6272] == encode(bank[::-1], m)[128:6272],
            error=float(abs(y - forward(bank)[0]).max()),
            encode_s=enc,
            decode_s=dec,
            eval_s=ev,
            mac=8 * 256 * 64 * 24,
            sha=hashlib.sha256(b).hexdigest(),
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
