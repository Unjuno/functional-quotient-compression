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


def expand(x):
    return np.repeat(x, 4 // len(x), axis=0)


def factor(v, r):
    w = v.transpose(1, 0, 2).reshape(16, -1)
    u, s, h = np.linalg.svd(w, full_matrices=False)
    return u[:, :r][None], (s[:r, None] * h[:r]).reshape(r, 4, 4).transpose(1, 0, 2)


def score(model, cache, x):
    q, o = model[:2]
    k, v = cache
    if len(model) == 5 and model[4].shape[1] == 5:
        v = v @ model[4]
    elif len(model) == 5:
        v = v[..., :4] + v[..., 4:] @ model[4]
    else:
        v = np.repeat(v, 4 // v.shape[1], axis=1)
    k = np.repeat(k, 4 // k.shape[1], axis=1)
    return ((softmax((x[:, None] @ q) @ k.swapaxes(-1, -2) / 2, axis=-1) @ v) @ o).sum(
        1
    )


def world(seed, kind):
    g = np.random.default_rng(seed)
    n = lambda *s: g.normal(0, 0.25, s).astype("f")
    q, o = n(4, 16, 4), n(4, 4, 16)
    a, b = n(G, 16, 4), n(G, 16, 4)
    d = n(4, 1, 4) * 2
    k = expand(a)
    v = b + n(1, 16, 1) @ (d - d.mean(0)) if kind == "aligned" else n(4, 16, 4)
    x = n(128, 1, 16) * 4
    z = n(128, 64, 16) * 4
    target = score([q, o, k, v], [z[:, None] @ k, z[:, None] @ v], x)
    pr = softmax(target, axis=-1)
    loss = lambda y: -(pr * log_softmax(y.astype(float), axis=-1)).sum(-1).mean()
    for m in ["MHA", "GQA2", "MQA", "joint", "mirror"]:
        start = time.perf_counter()
        if m == "mirror":
            base = v.mean(0, keepdims=True)
            u, h = factor(v - base, 1)
            model = [q, o, a, np.concatenate([base, u], -1), h]
        elif m == "joint":
            u, h = factor(v, 5)
            model = [q, o, a, u, h]
        else:
            h = {"MHA": 4, "MQA": 1, "GQA2": 2}[m]
            model = [q, o, *[w.reshape(h, -1, 16, 4).mean(1) for w in (k, v)]]
        blob = pack(model)
        model = unpack(blob)
        cache = [z[:, None] @ w for w in model[2:4]]
        payload = pack([y[0] for y in cache])
        prep = time.perf_counter() - start
        y = score(model, cache, x)
        np.testing.assert_allclose(
            score(unpack(blob), [c[None] for c in unpack(payload)], x[:1]),
            y[:1],
            atol=1e-6,
        )
        start = time.perf_counter()
        for _ in range(10):
            y = score(model, cache, x)
        wall = (time.perf_counter() - start) / 10
        if m == "joint":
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
            max_abs_vs_joint=diff,
            prep_s=prep,
            eval_s=wall,
            useful_MB_s=(len(payload) - 128) * 128 / wall / 1e6,
            macs=2560 + (1024 if m == "mirror" else 5120 if m == "joint" else 0),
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
                                "max_abs_vs_joint",
                            ]
                        ]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
