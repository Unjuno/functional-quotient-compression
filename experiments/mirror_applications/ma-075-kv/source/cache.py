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


def append(model, q, o, k, v, m):
    a, b, c, d, t = model
    w = np.stack([c, d], 1)
    u = np.stack([k, v]) - w[0]
    h = (u * w[1]).sum() / max((w[1] ** 2).sum(), 1e-20)
    if m == "hard":
        h = h > 0.5
    if m == "clip":
        h = np.clip(h, 0, 1)
    return [
        np.concatenate([a, q[None]]),
        np.concatenate([b, o[None]]),
        c,
        d,
        np.append(t, np.float32(h)),
    ]


def initial(q, o, k, v):
    return [
        q[:2],
        o[:2],
        *[np.stack([w[0], w[1] - w[0]]) for w in (k, v)],
        np.array([0, 1], "f"),
    ]


def score(model, cache, x):
    q, o = model[:2]
    if len(model) == 5:
        k, v = [a[:, :1] + a[:, 1:] * model[4][:, None, None] for a in cache]
    else:
        k, v = [np.repeat(a, 4 // a.shape[1], 1) for a in cache]
    return (softmax((x[:, None] @ q) @ k.swapaxes(-1, -2) / 2, axis=-1) @ v) @ o


def world(seed, kind):
    g = np.random.default_rng(seed)
    n = lambda *s: g.normal(0, 0.25, s).astype("f")
    q, o = n(4, 16, 4), n(4, 4, 16)
    a, b = n(G, 16, 4), n(G, 16, 4)
    t = np.array([0, 1, 0.4, 1.5], "f")[:, None, None]
    k, v = (
        [w[:1] + t * w[1:] for w in (a, b)]
        if kind == "aligned"
        else (n(4, 16, 4), n(4, 16, 4))
    )
    x = n(128, 1, 16) * 4
    z = n(128, 64, 16) * 4
    target = score([q, o, k, v], [z[:, None] @ k, z[:, None] @ v], x)
    pr = softmax(target, axis=-1)
    loss = lambda y: (
        -(pr[:, 2:] * log_softmax(y[:, 2:].astype(float), axis=-1)).sum(-1).mean()
    )
    for m in ["MHA", "GQA2", "MQA", "clip", "hard", "mirror"]:
        drift = 0.0
        sizes = []
        start = time.perf_counter()
        if m in ("clip", "hard", "mirror"):
            model = initial(q, o, k, v)
            for j in (2, 3):
                sizes.append(len(pack(model)))
                model = append(model, q[j], o[j], k[j], v[j], m)
        else:
            h = {"MHA": 4, "MQA": 1, "GQA2": 2}[m]
            model = [q, o, *[w.reshape(h, -1, 16, 4).mean(1) for w in (k, v)]]
        blob = pack(model)
        model = unpack(blob)
        cache = [z[:, None] @ w for w in model[2:4]]
        payload = pack([y[0] for y in cache])
        prep = time.perf_counter() - start
        y = score(model, cache, x)
        if sizes:
            old = initial(q, o, k, v)
            for j in (2, 3):
                prior = score(unpack(pack(old)), cache, x)
                old = append(old, q[j], o[j], k[j], v[j], m)
                after = score(unpack(pack(old)), cache, x)
                drift = max(drift, float(abs(after[:, :j] - prior).max()))
            np.testing.assert_equal(after, y)
        np.testing.assert_allclose(
            score(unpack(blob), [c[None] for c in unpack(payload)], x[:1]),
            y[:1],
            atol=1e-6,
        )
        start = time.perf_counter()
        for _ in range(10):
            y = score(model, cache, x)
        wall = (time.perf_counter() - start) / 10
        if m == "hard":
            control = y.copy()
        diff = float(abs(y - control).max()) if m == "mirror" else 0
        yield dict(
            seed=seed,
            drift=drift,
            prefix_bytes=sizes,
            kind=kind,
            mode=m,
            nll=loss(y),
            excess=loss(y) - loss(target),
            model=len(blob),
            cache=len(payload),
            total=len(blob) + len(payload),
            max_abs_vs_hard=diff,
            prep_s=prep,
            eval_s=wall,
            useful_MB_s=(len(payload) - 128) * 128 / wall / 1e6,
            macs=2560 + (2048 if m in ("clip", "hard", "mirror") else 0),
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
                                "max_abs_vs_hard",
                            ]
                        ]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
