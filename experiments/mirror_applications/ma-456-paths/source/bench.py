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


def rollout(buf, ids, d, x, route=False):
    m, _, [w, a, b, c] = load(buf)
    size = dict(online=0, path=5, mirror=9, packed=3, unsigned=5)[m]
    cache = np.zeros((64, size), "u1")
    out = np.empty_like(x)
    hits = mac = 0
    for j, i in enumerate(ids):
        row = cache[i]
        if size and row[0]:
            hits += 1
            if m == "packed":
                p = [(int(v) >> s) & 7 for v in row[1:] for s in (0, 4)]
                signs = [
                    -1 if int(v) & (8 << s) else 1 for v in row[1:] for s in (0, 4)
                ]
            else:
                p = row[1:5]
                if m == "path":
                    signs = np.where(np.tanh(d[j] @ a) @ c < 0, -1, 1)
                    mac += 4608
                elif m == "unsigned":
                    signs = [1] * 4
                else:
                    signs = row[5:].view("i1")
        else:
            h = np.tanh(d[j] @ a)
            p = (h @ b).reshape(4, 8).argmax(1)
            mac += 8192
            if m == "unsigned":
                signs = [1] * 4
            else:
                signs = np.where(h @ c < 0, -1, 1)
                mac += 512
            if size:
                row[0] = 1
                if m == "packed":
                    v = p + 8 * (signs < 0)
                    row[1:] = v[::2] + 16 * v[1::2]
                else:
                    row[1:5] = p
                    if m == "mirror":
                        row[5:].view("i1")[:] = signs
        if not route:
            y = x[j]
            for k, s in zip(p, signs):
                y = np.tanh(y @ w[k]) * float(s)
            out[j] = y
    return out, hits, mac, cache


def run(seed, kind):
    g = np.random.default_rng(seed)
    params = [np.linalg.qr(g.normal(size=(8, 16, 16)))[0]] + [
        g.normal(size=(n, k)) / np.sqrt(n) for n, k in [(32, 128), (128, 32), (128, 4)]
    ]
    ids = g.integers(64, size=2048)
    x = g.normal(size=(2048, 16)).astype("f")
    d = g.normal(size=(2048, 32)).astype("f")
    if kind == "aligned":
        d = d[ids]
    for m in ["online", "path", "mirror", "packed", "unsigned"]:
        b = pack(m, [64], params)
        y, h, mac, cache = rollout(b, ids, d, x)
        if m == "online":
            target = y
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            rollout(b, ids, d, x)
            ts.append(time.perf_counter() - t)
        t = time.perf_counter()
        rollout(b, ids, d, x, True)
        rt = time.perf_counter() - t
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(np.mean((target - y) ** 2)),
            hit=h / len(ids),
            model=len(b),
            live=len(cache.tobytes()),
            sha=hashlib.sha256(b).hexdigest(),
            route_s=rt,
            eval_s=statistics.median(ts),
            router_mac=mac,
            mac=mac + len(ids) * 1024,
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
