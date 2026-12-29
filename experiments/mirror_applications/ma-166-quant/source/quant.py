import numpy as np, json, time, sys, csv, hashlib
from pathlib import Path


def export(m, w, left, right, sign):
    scale = np.maximum(abs(w).max(-1, keepdims=True) / 7, 1e-20)
    q = np.rint(w / scale)
    i = (q + 7).astype("u1")
    packed = i[..., ::2] + 16 * i[..., 1::2]
    a = [packed[:1], scale[:1]]
    signed = left * sign[:, None, :]
    extra = []
    if m == "full":
        extra = [signed, right]
    if m == "shared":
        extra = [signed[:1], right[:1]]
    if m in ("mirror", "packed"):
        extra = [left[:1], right[:1], sign]
    if m == "offset":
        extra = [left[:1], right[:1], (signed - left[:1]).mean(1)]
    if m == "rank1":
        u, d, v = np.linalg.svd(signed @ right, full_matrices=False)
        extra = [u[:, :, :1] * d[:, None, :1], v[:, :1]]
    a.extend([z.astype("<f2") for z in extra])
    if m == "packed":
        a[-1] = np.packbits(sign > 0)
    return json.dumps([m, 64, 4, [(v.dtype.str, v.shape) for v in a]]).encode().ljust(
        128
    ) + b"".join(v.tobytes() for v in a)


def load(b):
    m, h, v, meta = json.loads(b[:128])
    assert (h, v) == (64, 4)
    a = []
    i = 128
    for typ, s in meta:
        z = np.frombuffer(b, typ, np.prod(s), i).reshape(s)
        a.append(z)
        i += z.nbytes
    assert i == len(b)
    return m, a


def decode(m, a):
    z = a[0]
    ix = np.stack([z % 16, z // 16], -1).reshape(*z.shape[:-1], 64)
    w = (ix.astype("f") - 7) * a[1]
    if m != "base":
        l, r = [z.astype("f") for z in a[2:4]]
        if m == "packed":
            l = l * (2 * np.unpackbits(a[4]).astype("f").reshape(4, 1, 4) - 1)
        if m == "mirror":
            l = l * a[4][:, None, :]
        if m == "offset":
            l = l + a[4][:, None, :]
        w = w + l @ r
    return np.broadcast_to(w, (4, 64, 64))


def run(seed, kind):
    g = np.random.default_rng(seed)
    base = g.normal(size=(1, 64, 64)).astype("f")
    left = g.normal(0, 0.5, (4, 64, 4)).astype("f")
    right = g.normal(0, 0.5, (4, 4, 64)).astype("f")
    if kind == "aligned":
        left[1:] = left[0]
        right[1:] = right[0]
    sign = g.choice([-1, 1], (4, 4)).astype("f")
    w = base + (left * sign[:, None, :]) @ right
    x = g.normal(size=(512, 64)).astype("f")
    y = x @ w
    for m in ["full", "base", "offset", "shared", "rank1", "packed", "mirror"]:
        b = export(m, base, left, right, sign)
        args = load(b)
        v = decode(*args)
        np.testing.assert_equal(v, decode(*load(bytes(bytearray(b)))))
        nmse = lambda a, b: (
            (np.square(a - b).sum((1, 2)) / np.square(a).sum((1, 2))).mean()
        ).item()
        start = time.perf_counter()
        for _ in range(100):
            decode(*args)
        dec = (time.perf_counter() - start) / 100
        start = time.perf_counter()
        for _ in range(100):
            x @ decode(*args)
        wall = (time.perf_counter() - start) / 100
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nmse=nmse(y, x @ v),
            weight_nmse=nmse(w, v),
            model=len(b),
            decode_s=dec,
            eval_s=wall,
            macs=4 * 512 * 64 * 64,
            updates=0,
            sha=hashlib.sha256(b).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for s in json.load(open("PROTOCOL.json"))[stage]["worlds_or_seeds"]
        for k in ["aligned", "private"]
        for r in run(s, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for r in rows:
        print(r["mode"], r["nmse"], r["model"])
