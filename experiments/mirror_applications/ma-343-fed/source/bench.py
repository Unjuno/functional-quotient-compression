import numpy as np, json, statistics, hashlib, time, sys, csv
from pathlib import Path


def encode(mode, parts, h=128):
    return json.dumps([mode, [x.shape for x in parts]]).encode().ljust(h) + b"".join(
        x.astype("<f4").tobytes() for x in parts
    )


def decode(b):
    m, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for s in shapes:
        a = np.frombuffer(b, "<f4", int(np.prod(s)), i).reshape(s)
        i += a.nbytes
        parts.append(a)
    assert i == len(b)
    return parts


def aggregate(m, base, u, v, a, b):
    projected = m in ["mirror", "projected", "server"]
    if projected:
        a, b = u.T @ a, v.T @ b
    if m == "mirror":
        msg = a @ b.transpose(0, 2, 1)
    else:
        msg = np.stack([a, b], 1)
    raw = b"".join(m.encode().ljust(16) + z.astype("<f4").tobytes() for z in msg)
    received = np.frombuffer(raw, "<f4").reshape(16, -1)[:, 4:].reshape(msg.shape)
    if m == "mirror":
        parts = [u, received.mean(0), v.T]
    else:
        a, b = received[:, 0], received[:, 1]
        if m in ["factor", "projected"]:
            l, r = a.mean(0), b.mean(0)
            parts = [u @ l, (v @ r).T] if projected else [l, r.T]
        else:
            d = (a @ b.transpose(0, 2, 1)).mean(0)
            if m == "full":
                parts = [d]
            elif m == "server":
                parts = [u, d, v.T]
            else:
                l, s, r = np.linalg.svd(d, full_matrices=False)
                parts = [l[:, :4] * s[:4], r[:4]]
    return (
        encode(m, [base, *parts]),
        len(raw),
        len(encode("frames", [u, v])) if projected else 0,
    )


def timed(fn):
    times = []
    for _ in range(24):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return result, statistics.median(times[3:])


def run(seed, kind):
    rng = np.random.default_rng(seed)

    def normal(*s):
        return rng.standard_normal(s).astype("f")

    base = normal(32, 32) * 0.05
    u, v = [np.linalg.qr(normal(32, 4))[0] for _ in range(2)]
    sign = rng.choice([-1.0, 1.0], (16, 1, 2)).astype("f")
    a, b = [
        (
            f @ (normal(4, 2) + 0.4 * normal(16, 4, 2))
            if kind == "aligned"
            else 0.35 * normal(16, 32, 2)
        )
        * sign
        for f in (u, v)
    ]
    d = (a @ b.transpose(0, 2, 1)).mean(0)
    x = normal(1024, 32)
    y = x @ (base + d)
    for m in ["full", "svd", "factor", "projected", "server", "mirror"]:
        (payload, up, down), agg = timed(lambda: aggregate(m, base, u, v, a, b))
        w, *parts = decode(payload)
        delta = parts[0]
        for z in parts[1:]:
            delta = delta @ z

        def forward():
            z = x
            for p in parts:
                z = z @ p
            return x @ w + z

        out, ev = timed(forward)
        np.testing.assert_allclose(out, x @ (w + delta), rtol=1e-4, atol=2e-5)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(((delta - d) ** 2).sum() / (d * d).sum()),
            nmse=float(((out - y) ** 2).sum() / (y * y).sum()),
            model=len(payload),
            sha=hashlib.sha256(payload).hexdigest(),
            uplink=up,
            broadcast_each=down,
            total_first=up + 16 * down,
            aggregate_s=agg,
            eval_s=ev,
            examples=1024,
            mac_per_example=sum(p.size for p in [w, *parts]),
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
