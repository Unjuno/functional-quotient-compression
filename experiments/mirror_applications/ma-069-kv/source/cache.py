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


def encode(x):
    scale = np.maximum(abs(x).max((-2, -1), keepdims=True) / 127, 1e-20)
    return scale, np.rint(x / scale).astype("i1")


def serialize(cache):
    n = cache[0][0].shape[1]
    return json.dumps(["int8", n, 64, 4]).encode().ljust(128) + b"".join(
        s[0].astype("<f4").tobytes() + q[0].tobytes() for s, q in cache
    )


def restore(blob):
    tag, n, a, b = json.loads(blob[:128])
    assert tag == "int8" and len(blob) == 128 + 2 * n * (4 + a * b)
    return [
        (
            np.frombuffer(blob, "<f4", n, i).reshape(1, n, 1, 1),
            np.frombuffer(blob, "i1", n * a * b, i + 4 * n).reshape(1, n, a, b),
        )
        for i in (128, 128 + n * (4 + a * b))
    ]


def decode(cache):
    return [s * q for s, q in cache]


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
    t = g.uniform(-1, 1, (len(S), 4)).astype("f")
    r = rot(t[0] if "K" in S else np.zeros(4))
    l = rot(t[-1] if "V" in S else np.zeros(4))
    k, v = expand(a) @ r, expand(b) @ l
    if kind == "private":
        if "K" in S:
            k = n(4, 16, 4)
        if "V" in S:
            v = n(4, 16, 4)
    x = n(128, 1, 16) * 4
    z = n(128, 64, 16) * 4
    target = score([q, o, k, v], [z[:, None] @ k, z[:, None] @ v], x)
    pr = softmax(target, axis=-1)
    loss = lambda y: -(pr * log_softmax(y.astype(float), axis=-1)).sum(-1).mean()
    for m in ["MHA", "GQA2", "MQA", "absorbed", "mirror"]:
        start = time.perf_counter()
        if m == "mirror":
            model = [q, o, a, b, t]
        elif m == "absorbed":
            model = [q @ r.transpose(0, 2, 1), l @ o, a, b]
        else:
            h = {"MHA": 4, "MQA": 1, "GQA2": 2}[m]
            model = [q, o, *[w.reshape(h, -1, 16, 4).mean(1) for w in (k, v)]]
        blob = pack(model)
        model = unpack(blob)
        cache = [z[:, None] @ w for w in model[2:4]]
        cache = [encode(y) for y in cache]
        payload = serialize(cache)
        prep = time.perf_counter() - start
        y = score(model, decode(cache), x)
        np.testing.assert_allclose(
            score(unpack(blob), decode(restore(payload)), x[:1]),
            y[:1],
            atol=1e-6,
        )
        start = time.perf_counter()
        for _ in range(10):
            y = score(model, decode(cache), x)
        wall = (time.perf_counter() - start) / 10
        if m == "absorbed":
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
            max_abs_vs_absorbed=diff,
            prep_s=prep,
            eval_s=wall,
            useful_MB_s=(len(payload) - 128) * 128 / wall / 1e6,
            macs=2560 + (4096 * len(S) if m == "mirror" else 0),
            updates=0,
            sha=hashlib.sha256(blob + payload).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for seed in p[stage]["worlds_or_seeds"]
        for k in ["aligned", "private"]
        for r in world(seed, k)
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
    for k in ["aligned", "private"]:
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
                                "max_abs_vs_absorbed",
                            ]
                        ]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
