import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def signs(seed, shape):
    return np.random.default_rng(seed).choice([-1, 1], shape).astype("i1")


def bind(m, a, seed, inverse=False):
    if m == "shift":
        return np.stack(
            [np.roll(row, (-1 if inverse else 1) * j * 63) for j, row in enumerate(a)]
        )
    if m == "majority":
        return a
    return a * signs(seed, a.shape)


def threshold(z, seed):
    return np.where(z == 0, signs(seed + 1, z.shape), np.sign(z)).astype("i1")


def dump(m, w, t, seed):
    h = json.dumps([m, len(t), seed, 32]).encode().ljust(128) + w.tobytes()
    if m == "packed":
        return h + np.packbits(t).tobytes()
    z = bind(m, 2 * t.astype("i1") - 1, seed).sum(0, dtype="i1")
    return h + (
        z.tobytes() if m == "int8" else np.packbits(threshold(z, seed) > 0).tobytes()
    )


def load(b):
    m, n, seed, d = json.loads(b[:128])
    w = np.frombuffer(b, "<f4", count=1024, offset=128).reshape(d, d)

    def masks():
        z = np.frombuffer(b, "u1", offset=4224)
        if m == "packed":
            return np.unpackbits(z).reshape(n, d, d)
        v = (
            threshold(z.view("i1").reshape(d, d), seed)
            if m == "int8"
            else 2 * np.unpackbits(z).astype("i1").reshape(d, d) - 1
        )
        return bind(m, np.broadcast_to(v, (n, d, d)), seed, True) > 0

    return masks, lambda x: x @ (w * masks()[:-1])


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = (g.normal(size=(32, 32)) / 32**0.5).astype("f")
    t = (g.random((32, 32)) < 0.5) ^ (
        g.random((16, 32, 32)) < (0.1 if kind == "aligned" else 0.5)
    )
    x = g.normal(size=(16, 256, 32)).astype("f")
    for n in [2, 4, 8, 16]:
        test = x[: n - 1]
        y = test @ (w * t[: n - 1])
        for m in ["packed", "majority", "shift", "int8", "mirror"]:
            b = dump(m, w, t[:n], seed + 1000)
            masks, f = load(b)
            out = f(test)
            v = masks()
            np.testing.assert_equal(out, load(bytes(bytearray(b)))[1](test))
            if m == "int8":
                ref = v
            if m == "mirror":
                np.testing.assert_equal(v, ref)
            times = []
            for _ in range(24):
                start = time.perf_counter()
                f(test)
                times.append(time.perf_counter() - start)
            yield dict(
                seed=seed,
                kind=kind,
                n=n,
                mode=m,
                nmse=float(((out - y) ** 2).sum() / (y**2).sum()),
                agreement=float((out.argmax(-1) == y.argmax(-1)).mean()),
                biterror=float((v[:-1] != t[: n - 1]).mean()),
                model=len(b),
                mask_bits=8 * (len(b) - 4224),
                sha=hashlib.sha256(b).hexdigest(),
                updates=0,
                eval_s=statistics.median(times[3:]),
                examples=len(test) * 256,
                mac_per_input=1024,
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
