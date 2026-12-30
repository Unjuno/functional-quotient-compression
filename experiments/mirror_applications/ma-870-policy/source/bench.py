import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def pack(*p):
    return json.dumps([list(u.shape) for u in p]).encode().ljust(128) + b"".join(
        u.numpy().tobytes() for u in p
    )


def load(raw):
    s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return [v.reshape(t) for t, v in zip(s, z.split([int(np.prod(t)) for t in s]))]


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


import zlib


def encode(m, x):
    h = m.encode().ljust(128)
    b = x[:48].mean(0) > 0.5
    base = np.packbits(b).tobytes()
    if m == "packed":
        return h + np.packbits(x).tobytes()
    if m == "shared":
        return h + base
    if m == "hyper":
        u = torch.tensor(x, dtype=torch.float32)
        a = u[:48].mean(0)
        v = torch.linalg.svd(u[:48] - a, full_matrices=False).Vh[:4]
        return pack(a, v, (u - a) @ v.T)
    if m == "zlib":
        return h + base + zlib.compress(np.packbits(x ^ b).tobytes(), 9)
    out = h + base
    for row in x:
        ids = np.flatnonzero(row ^ b).astype("uint8")[: 2 if m == "budget" else 256]
        out += bytes([len(ids)]) + ids.tobytes()
    return out


def decode(m, raw):
    if m == "hyper":
        a, v, c = load(raw)
        return (a + c @ v > 0.5).numpy()

    def unpack(buf):
        return np.unpackbits(np.frombuffer(buf, "uint8")).reshape(-1, 256).astype(bool)

    if m == "packed":
        return unpack(raw[128:])
    y = unpack(raw[128:160]).repeat(64, 0)
    if m == "shared":
        return y
    if m == "zlib":
        return y ^ unpack(zlib.decompress(raw[160:]))
    i = 160
    for row in y:
        n = raw[i]
        row[np.frombuffer(raw, "uint8", n, i + 1)] ^= True
        i += 1 + n
    assert i == len(raw)
    return y


def play(m, raw, obs):
    y = decode(m, raw)
    wire = (
        np.tile(np.arange(256, dtype="uint8"), 64).tobytes()
        + y.astype("uint8").tobytes()
        + obs[y].tobytes()
    )
    return y, len(wire)


def run(seed, kind):
    rng = np.random.default_rng(seed)
    x = np.tile(rng.random(256) < 0.5, (64, 1))
    for row in x:
        row[rng.permutation(256)[: 4 if kind == "aligned" else 64]] ^= True
    obs = rng.normal(size=x.shape).astype("f")
    for m in ["mirror", "packed", "shared", "zlib", "hyper", "budget"]:
        raw = encode(m, x)
        (y, w), e = timed(lambda: play(m, raw, obs))

        def unique(n):
            return float(
                (np.unique(y[:, :n], axis=0, return_counts=True)[1] == 1).sum() / 64
            )

        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((x != y).mean()),
            new=float((x[48:] != y[48:]).mean()),
            false_allow=int((y & ~x).sum()),
            model=len(raw),
            private=(len(raw) - 160) / 64
            if m in ("mirror", "budget", "zlib")
            else dict(packed=32, shared=0, hyper=16)[m],
            wire=w,
            short=unique(16),
            long=unique(256),
            mac=65536 if m == "hyper" else 0,
            eval_s=e,
            sha=hashlib.sha256(raw).hexdigest(),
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
