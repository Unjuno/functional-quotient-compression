import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def walsh(n):
    a = (np.arange(n)[:, None] >> np.arange(5)) & 1
    return (a @ a.T) % 2


def pack(m, v, group, books):
    h = json.dumps([m, [c.shape[1] for c in books]]).encode().ljust(128)
    return (
        h
        + v.astype("<f4").tobytes()
        + (np.packbits(group).tobytes() if len(books) > 1 else b"")
        + b"".join(np.packbits(c).tobytes() for c in books)
    )


def decode(b, raw, side):
    m, lengths = json.loads(b[:128])
    v = np.frombuffer(b, "<f4", 512, 128).reshape(32, 16)
    group = np.zeros(32, int)
    off = 2176
    if len(lengths) > 1:
        group = np.unpackbits(np.frombuffer(b, "u1", 4, off))
        off += 4
        side = np.unpackbits(side)
    else:
        side = np.zeros(len(raw), int)
    j = np.empty(len(side), int)
    for l, d in enumerate(lengths):
        ids = np.flatnonzero(group == l)
        n = len(ids) * d // 8
        c = (
            np.unpackbits(np.frombuffer(b, "u1", n, off)).reshape(-1, d).astype("f") * 2
            - 1
        )
        off += n
        mask = side == l
        x = np.unpackbits(raw[mask], axis=1)[:, :d].astype("f") * 2 - 1
        j[mask] = ids[(x @ c.T).argmax(1)]
    return j, v[j]


def run(seed, kind):
    g = np.random.default_rng(seed)
    high = np.arange(32) >= 16
    v = g.normal(size=(32, 16)).astype("f")
    if kind == "aligned":
        v[:16] *= 0.1
    ids = g.permutation(np.tile(np.arange(32), 256))
    noise = g.random((len(ids), 32)) < 0.15
    for m in ["fixed", "random", "mirror", "reverse", "shuffle", "split"]:
        group = high.astype(int)
        if m in ["fixed", "random"]:
            group *= 0
            books = [
                walsh(32)[:, :25] if m == "fixed" else g.integers(2, size=(32, 25))
            ]
        else:
            if m == "reverse":
                group = 1 - group
            if m == "shuffle":
                group = g.permutation(group)
            books = [
                np.tile(walsh(16), (1, 2))[:, :d]
                for d in ([24, 24] if m == "split" else [16, 32])
            ]
        b = pack(m, v, group, books)
        raw = np.zeros((len(ids), 4), "u1")
        bits = mac = 0
        for l, c in enumerate(books):
            keys = np.flatnonzero(group == l)
            mask = group[ids] == l
            d = c.shape[1]
            packet = np.packbits(
                c[np.searchsorted(keys, ids[mask])] ^ noise[mask, :d], axis=1
            )
            raw[mask, : packet.shape[1]] = packet
            bits += int(mask.sum()) * (d + int(len(books) > 1))
            mac += int(mask.sum()) * c.size
        side = np.packbits(group[ids])
        j, y = decode(b, raw, side)
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            decode(b, raw, side)
            ts.append(time.perf_counter() - t)
        miss = j != ids
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(np.mean((y - v[ids]) ** 2)),
            miss=miss.mean(),
            high=miss[high[ids]].mean(),
            low=miss[~high[ids]].mean(),
            model=len(b),
            bits=bits,
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            mac=mac,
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
