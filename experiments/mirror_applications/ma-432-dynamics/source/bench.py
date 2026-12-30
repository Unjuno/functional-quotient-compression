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


def decode(buf, x):
    m, (k, n, h), [w] = load(buf)
    if m == "independent":
        s = x @ w
    elif m == "sequential":
        s = []
        for _ in range(k):
            x = x @ w
            s.append(x)
        s = np.stack(s)
    else:
        s = np.zeros((k, *x.shape), "f")
        for _ in range(n):
            f = np.concatenate([x[None], s[:-1]]) @ w
            s = f if m == "synchronous" else s + h * (f - s)
    return s.argmax(2)


def run(seed, kind, gate=False):
    k = 4 if kind == "aligned" else 12
    g = np.random.default_rng(seed)
    x = g.normal(size=(512, 16)).astype("f")
    w = np.linalg.qr(g.normal(size=(16, 16)))[0]
    powers = np.stack([np.linalg.matrix_power(w, j + 1) for j in range(k)])
    target = (x @ powers).argmax(2)
    for m, n in [
        ("sequential", k),
        ("synchronous", k),
        ("independent", 1),
        ("mirror", 16),
        ("half", 8),
    ]:
        if gate and m not in ["sequential", "synchronous"]:
            continue
        b = pack(m, [k, n, 0.5], [powers if m == "independent" else w])
        ok = decode(b, x) == target
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(b, x)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            joint=ok.all(0).mean(),
            slot=ok.mean(),
            model=len(b),
            sha=hashlib.sha256(b).hexdigest(),
            eval_s=statistics.median(ts),
            nfe=n,
            mac=512 * 256 * k * (1 if m in ["independent", "sequential"] else n),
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
