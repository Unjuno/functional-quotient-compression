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


def fit(x, signed):
    c = x[..., :4, :].copy()
    for step in range(9):
        bank = np.concatenate((c, -c), axis=-2) if signed else c
        d = (bank**2).sum(-1)[..., None, :] - 2 * x @ bank.swapaxes(-1, -2)
        j = d.argmin(-1)
        if step == 8:
            return c, j.astype("u1")
        weights = np.eye(4, dtype="f")[j % 4].swapaxes(-1, -2)
        count = weights.sum(-1, keepdims=True)
        sums = weights @ (x * np.where(j[..., None] >= 4, -1.0, 1.0).astype("f"))
        c = np.where(count > 0, sums / np.maximum(count, 1), c)


def encode(x, m):
    if m == "product":
        a, j = fit(x[..., :2], False)
        b, k = fit(x[..., 2:], False)
        c = np.concatenate((a, b), -1)
        j = j + 4 * k
    else:
        c, j = fit(x, m == "mirror")
    return c, j[..., ::2] + 16 * j[..., 1::2]


def serialize(cache, m):
    n = cache[0][0].shape[1]
    return json.dumps([m, n, 64, 4]).encode().ljust(128) + b"".join(
        c[0].astype("<f4").tobytes() + q[0].tobytes() for c, q in cache
    )


def restore(blob):
    m, n, a, b = json.loads(blob[:128])
    assert len(blob) == 128 + 192 * n
    return [
        (
            np.frombuffer(blob, "<f4", 16 * n, i).reshape(1, n, 4, 4),
            np.frombuffer(blob, "u1", 32 * n, i + 64 * n).reshape(1, n, 32),
        )
        for i in (128, 128 + 96 * n)
    ], m


def decode(cache, m):
    out = []
    for c, q in cache:
        j = np.stack([q % 16, q // 16], -1).reshape(*q.shape[:2], 64)
        v = np.take_along_axis(c, (j % 4)[..., None], 2)
        if m == "product":
            v[..., 2:] = np.take_along_axis(c[..., 2:], (j // 4)[..., None], 2)
        if m == "mirror":
            v *= np.where(j[..., None] >= 4, -1, 1)
        out.append(v)
    return out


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
    for m in ["MHA", "GQA2", "MQA", "product", "mirror"]:
        start = time.perf_counter()
        h = {"MHA": 4, "MQA": 1}.get(m, 2)
        model = [q, o, *[w.reshape(h, -1, 16, 4).mean(1) for w in (k, v)]]
        blob = pack(model)
        model = unpack(blob)
        cache = [z[:, None] @ w for w in model[2:4]]
        cache = [encode(y, m) for y in cache]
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
        if m == "product":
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
            max_abs_vs_product=diff,
            prep_s=prep,
            eval_s=wall,
            useful_MB_s=(len(payload) - 128) * 128 / wall / 1e6,
            macs=2560,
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
                                "max_abs_vs_product",
                            ]
                        ]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
