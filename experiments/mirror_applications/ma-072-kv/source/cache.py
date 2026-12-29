import numpy as np, time, json, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax, log_softmax

p = json.load(open("PROTOCOL.json"))
S = p["title"]
G = 2 if S == "KV" else 1


def rot(t):
    return (
        np.cos(t[:, None, None]) * np.eye(4)
        + np.sin(t[:, None, None]) * np.kron(np.eye(2), [[0, -1], [1, 0]])
    ).astype("f")


def pack(xs):
    return json.dumps([S, [x.shape for x in xs]]).encode().ljust(128) + b"".join(
        x.astype("<f4").tobytes() for x in xs
    )


def unpack(b):
    s, d = json.loads(b[:128])
    assert s == S
    i = 128
    out = []
    for sh in d:
        x = np.frombuffer(b, "<f4", int(np.prod(sh)), i).reshape(sh)
        out.append(x)
        i += x.nbytes
    assert i == len(b)
    return out


def matrices(m):
    if m == "mirror":
        signs = np.ones((8, 4), dtype="f")
        signs[:, :3] = 1 - 2 * ((np.arange(8)[:, None] >> np.arange(3)) & 1)
        return signs[:, :, None] * matrices("Hadamard")
    if m == "Hadamard":
        return np.kron([[1, 1], [1, -1]], [[1, 1], [1, -1]]).astype("f")[None] / 2
    return np.eye(4, dtype="f")[None]


def encode(x, m):
    opts = []
    for j in range(8 if m in ("mirror", "clip") else 1):
        r = matrices(m)[j if m == "mirror" else 0]
        y = x @ r
        s = np.maximum(
            abs(y).max((-2, -1), keepdims=True)
            * (0.65 + 0.05 * j if m == "clip" else 1)
            / 7,
            1e-20,
        )
        q = np.rint(y / s).clip(-7, 7).astype("i1")
        err = ((x - (s * q) @ r.T) ** 2).sum((-2, -1))
        opts.append((err, s, q))
    idx = np.argmin([v[0] for v in opts], axis=0).astype("u1")
    ij = np.indices(idx.shape)
    s, q = [np.stack(v)[idx, *ij] for v in list(zip(*opts))[1:]]
    flat = (q + 7).reshape(*idx.shape, -1).astype("u1")
    return idx, s, flat[..., ::2] + 16 * flat[..., 1::2]


def serialize(cache, m):
    n = cache[0][0].shape[1]
    return (
        json.dumps([m, n, 64, 4]).encode().ljust(128)
        + b"".join(
            (idx[0].tobytes() if m in ("clip", "mirror") else b"")
            + s[0].astype("<f4").tobytes()
            + q[0].tobytes()
            for idx, s, q in cache[:1]
        )
        + cache[1][0].astype("<f4").tobytes()
    )


def restore(blob):
    m, n, a, b = json.loads(blob[:128])
    i = 128

    def get(dtype, size):
        nonlocal i
        x = np.frombuffer(blob, dtype, size, i)
        i += x.nbytes
        return x

    out = []
    for _ in range(1):
        idx = (
            get("u1", n).reshape(1, n)
            if m in ("clip", "mirror")
            else np.zeros((1, n), "u1")
        )
        out.append(
            (
                idx,
                get("<f4", n).reshape(1, n, 1, 1),
                get("u1", 128 * n).reshape(1, n, 128),
            )
        )
    out.append(get("<f4", n * 256).reshape(1, n, 64, 4))
    assert i == len(blob)
    return out, m


def decode(cache, m):
    out = []
    for idx, s, q in cache[:1]:
        v = (
            np.stack([q % 16, q // 16], -1).reshape(*idx.shape, 64, 4).astype("f") - 7
        ) * s
        if m in ("mirror", "Hadamard"):
            v = v @ matrices(m)[idx].swapaxes(-2, -1)
        out.append(v)
    return out + [cache[1]]


def expand(x):
    return np.repeat(x, 4 // len(x), axis=0)


def score(model, cache, x):
    q, o = model[:2]
    k, v = [np.repeat(a, 4 // a.shape[1], axis=1) for a in cache]
    if len(model) > 4:
        if "K" in S:
            k = k @ rot(model[4][0])
        if "V" in S:
            v = v @ rot(model[4][-1])
    return ((softmax((x[:, None] @ q) @ k.swapaxes(-1, -2) / 2, axis=-1) @ v) @ o).sum(
        1
    )


def world(seed, kind):
    g = np.random.default_rng(seed)
    n = lambda *s: g.normal(0, 0.25, s).astype("f")
    q, o = n(4, 16, 4), n(4, 4, 16)
    a, b = n(G, 16, 4), n(G, 16, 4)
    if kind == "spike":
        a[..., 0] *= 5
        b[..., 0] *= 5
    k, v = expand(a), expand(b)
    x = n(128, 1, 16) * 4
    z = n(128, 64, 16) * 4
    target = score([q, o, k, v], [z[:, None] @ k, z[:, None] @ v], x)
    pr = softmax(target, axis=-1)
    loss = lambda y: -(pr * log_softmax(y.astype(float), axis=-1)).sum(-1).mean()
    for m in ["MHA", "GQA2", "MQA", "Hadamard", "clip", "mirror"]:
        start = time.perf_counter()
        h = {"MHA": 4, "MQA": 1}.get(m, 2)
        model = [q, o, *[w.reshape(h, -1, 16, 4).mean(1) for w in (k, v)]]
        blob = pack(model)
        model = unpack(blob)
        cache = [z[:, None] @ w for w in model[2:4]]
        cache = [encode(cache[0], m), cache[1]]
        payload = serialize(cache, m)
        prep = time.perf_counter() - start
        y = score(model, decode(cache, m), x)
        np.testing.assert_allclose(
            score(unpack(blob), decode(*restore(payload)), x[:1]),
            y[:1],
            atol=1e-6,
        )
        start = time.perf_counter()
        for _ in range(10):
            y = score(model, decode(cache, m), x)
        wall = (time.perf_counter() - start) / 10
        if m == "clip":
            control = y.copy()
        diff = float(abs(y - control).max()) if m == "mirror" else 0
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            nll=loss(y),
            excess=loss(y) - loss(target),
            model=len(blob),
            cache=len(payload),
            total=len(blob) + len(payload),
            max_abs_vs_clip=diff,
            prep_s=prep,
            eval_s=wall,
            useful_MB_s=(len(payload) - 128) * 128 / wall / 1e6,
            macs=2560 + (2048 if m in ("mirror", "Hadamard") else 0),
            updates=0,
            sha=hashlib.sha256(blob + payload).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ["iid", "spike"]
        for r in world(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for k in ["iid", "spike"]:
        for m in dict.fromkeys(r["mode"] for r in rows):
            print(
                k,
                m,
                np.mean(
                    [
                        [
                            r[h]
                            for h in [
                                "excess",
                                "model",
                                "cache",
                                "eval_s",
                                "max_abs_vs_clip",
                            ]
                        ]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
