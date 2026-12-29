import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def shifts(mask, idx):
    return np.stack([np.roll(mask, int(i)) for i in idx])


def dump(m, c, w, t):
    h = json.dumps([m, 8, 32, 16]).encode().ljust(128) + c.tobytes()
    if m == "private":
        return h + w[t].tobytes() + np.packbits(t).tobytes()
    avg = (w * t[:, :, None]).sum(0) / t.sum(0).clip(1).astype("f")[:, None]
    h += avg.tobytes()
    if m == "packed":
        return h + np.packbits(t).tobytes()
    if m == "tied":
        return h + np.packbits(t[0]).tobytes()
    idx = (shifts(t[0], range(32))[:, None] == t).sum(2).argmax(0)
    h += np.packbits(t[0]).tobytes() + idx.astype("u1").tobytes()
    if m == "correct":
        h += np.flatnonzero(t != shifts(t[0], idx)).astype("u1").tobytes()
    return h


def load(b):
    m = json.loads(b[:128])[0]
    c = np.frombuffer(b, "<f4", count=256, offset=128).reshape(8, 32)
    n = 2048 if m == "private" else 512
    w = np.frombuffer(b, "<f4", count=n, offset=1152).reshape(-1, 16)
    z = np.frombuffer(b, "u1", offset=1152 + 4 * n)

    def f(x, ids=None):
        if ids is None:
            ids = (2 * x @ c.T - (c * c).sum(1)).argmax(1)
        if m in ["private", "packed"]:
            t = np.unpackbits(z).reshape(8, 32)
        else:
            t = shifts(np.unpackbits(z[:4]), z[4:12] if m != "tied" else np.zeros(8))
            if m == "correct":
                t.flat[z[12:]] ^= 1
        rows = np.nonzero(t)[1].reshape(8, 16)
        a = w.reshape(8, 16, 16) if m == "private" else w[rows]
        return np.einsum("ni,nij->nj", np.take_along_axis(x, rows[ids], 1), a[ids]), ids

    return f


def run(seed, kind):
    g = np.random.default_rng(seed)

    def rand(*s):
        return g.normal(size=s).astype("f")

    centers = rand(8, 32)
    c = centers + rand(8, 128, 32).mean(1)
    x = (centers[:, None] + rand(8, 256, 32)).reshape(-1, 32)
    ids = np.arange(8).repeat(256)
    w = rand(8, 32, 16) / 4
    t = rand(8, 32).argsort(1) < 16
    if kind == "aligned":
        w[:] = w[0]
        t = shifts(t[0], g.integers(32, size=8))
        for row in t:
            row[[g.choice(np.flatnonzero(row)), g.choice(np.flatnonzero(~row))]] ^= True
    target = load(dump("private", c, w, t))(x, ids)[0]
    for m in ["private", "packed", "tied", "correct", "mirror"]:
        b = dump(m, c, w, t)
        f = load(b)
        out, j = f(x)
        np.testing.assert_equal(out, load(bytes(bytearray(b)))(x)[0])
        if m == "packed":
            ref = out
        if m == "correct":
            np.testing.assert_equal(out, ref)
        times = []
        for _ in range(24):
            start = time.perf_counter()
            f(x)
            times.append(time.perf_counter() - start)

        def err(v):
            return float(((v - target) ** 2).sum() / (target**2).sum())

        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=err(out),
            oracle=err(f(x, ids)[0]),
            accuracy=float((ids == j).mean()),
            model=len(b),
            router=1024,
            mask_bits=8 * (len(b) - 1152 - (8192 if m == "private" else 2048)),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            eval_s=statistics.median(times[3:]),
            examples=2048,
            active=256,
            router_macs=256,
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
