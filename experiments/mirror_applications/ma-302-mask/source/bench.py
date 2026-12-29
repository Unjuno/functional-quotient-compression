import numpy as np, json, time, csv, statistics, sys, hashlib
from pathlib import Path


def shift(a, s):
    return np.stack([np.roll(x, int(j), axis=-1) for x, j in zip(a, s)])


def dump(m, w, t, seed):
    h = json.dumps([m, 16, 32]).encode().ljust(128) + w.tobytes()
    if m == "packed":
        return h + np.packbits(t).tobytes()
    if m in ["mirror", "random"]:
        s = (
            np.random.default_rng(seed).integers(32, size=16)
            if m == "random"
            else np.stack(
                [(t == np.roll(t[0], j, -1)).sum((1, 2)) for j in range(32)]
            ).argmax(0)
        )
        return (
            h
            + s.astype("u1").tobytes()
            + np.packbits(shift(t, -s).sum(0) >= 8).tobytes()
        )
    a = t.sum(0) >= 8
    h += np.packbits(a).tobytes()
    if m == "xor":
        for row in t:
            ix = np.flatnonzero(row != a)
            h += np.asarray([len(ix), *ix], "<u2").tobytes()
    return h


def load(b):
    m, n, d = json.loads(b[:128])
    w = np.frombuffer(b, "<f4", count=d * d, offset=128).reshape(d, d)

    def masks():
        z = np.frombuffer(b, "u1", offset=4224)
        if m == "packed":
            return np.unpackbits(z).reshape(n, d, d)
        if m in ["mirror", "random"]:
            return shift(
                np.broadcast_to(np.unpackbits(z[n:]).reshape(d, d), (n, d, d)), z[:n]
            )
        a = np.tile(np.unpackbits(z[:128]), (n, 1))
        if m == "xor":
            ix = z[128:].view("<u2")
            for row in a:
                count = int(ix[0])
                row[ix[1 : count + 1]] ^= 1
                ix = ix[count + 1 :]
        return a.reshape(n, d, d)

    return masks, lambda x: x @ (w * masks())


def run(seed, kind):
    g = np.random.default_rng(seed)
    w = (g.normal(size=(32, 32)) / 32**0.5).astype("f")
    a = g.normal(size=(32, 32))
    z = g.normal(size=(16, 32, 32))
    if kind == "aligned":
        z = shift(np.broadcast_to(a, z.shape), g.integers(32, size=16)) + 0.05 * z
    t = z > 0
    x = g.normal(size=(16, 256, 32)).astype("f")
    y = x @ (w * t)
    for m in ["packed", "shared", "random", "xor", "mirror"]:
        b = dump(m, w, t, seed + 1000)
        masks, f = load(b)
        out = f(x)
        v = masks()
        np.testing.assert_equal(out, load(bytes(bytearray(b)))[1](x))
        if m in ["packed", "xor"]:
            np.testing.assert_equal(v, t)
        i, j = np.triu_indices(16, 1)
        times = []
        for _ in range(24):
            start = time.perf_counter()
            f(x)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=float(((out - y) ** 2).sum() / (y**2).sum()),
            agreement=float((out.argmax(-1) == y.argmax(-1)).mean()),
            biterror=float((v != t).mean()),
            diversity=float((v[i] != v[j]).mean()),
            model=len(b),
            mask_bits=8 * (len(b) - 4224),
            sha=hashlib.sha256(b).hexdigest(),
            updates=0,
            eval_s=statistics.median(times[3:]),
            examples=4096,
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
