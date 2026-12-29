import numpy as np, time, json, sys, csv, hashlib
from pathlib import Path
from scipy.special import softmax, log_softmax

p = json.load(open("PROTOCOL.json"))
mode = "test"
S = p["title"]
G = 2 if S == "KV" else 1


def rot(t):
    return (
        np.cos(t[:, None, None]) * np.eye(4)
        + np.sin(t[:, None, None]) * np.kron(np.eye(2), [[0, -1], [1, 0]])
    ).astype("f")


def pack(xs):
    return json.dumps([S, mode, [x.shape for x in xs]]).encode().ljust(128) + b"".join(
        x.astype("<f4").tobytes() for x in xs
    )


def unpack(b):
    global mode
    s, mode, d = json.loads(b[:128])
    assert s == S
    i = 128
    out = []
    for sh in d:
        x = np.frombuffer(b, "<f4", int(np.prod(sh)), i).reshape(sh)
        out.append(x)
        i += x.nbytes
    assert i == len(b)
    return out


def turn(v):
    return np.stack([v[..., 1], -v[..., 0], v[..., 3], -v[..., 2]], -1)


def views(k, v, t):
    a = np.tanh(k[..., :1])
    return np.cos(a) * v + np.sin(a) * turn(v) * t[:, None, None]


def score(model, cache, x):
    q, o = model[:2]
    k, v = cache
    h = x[:, None] @ q
    if len(model) == 5 and mode == "gated":
        a = np.tanh(k[..., 0])[:, :, None, :]
        kt = k.swapaxes(-1, -2)
        logits = (
            np.cos(a) * (h @ kt) - np.sin(a) * (turn(h) @ kt) * model[4][:, None, None]
        )
    else:
        keys = (
            views(k, k, model[4])
            if len(model) == 5
            else np.repeat(k, 4 // k.shape[1], 1)
        )
        logits = h @ keys.swapaxes(-1, -2)
    u = softmax(logits / 2, axis=-1) @ v
    return (u @ o).sum(1)


def world(seed, kind):
    global mode
    g = np.random.default_rng(seed)
    n = lambda *s: g.normal(0, 0.25, s).astype("f")
    q, o = n(4, 16, 4), n(4, 4, 16)
    a, b = n(1, 16, 4), n(1, 16, 4)
    t = np.array([1, 1, -1, -1], "f")
    x = n(128, 1, 16) * 4
    z = n(128, 64, 16) * 4
    k, v = z[:, None] @ a, z[:, None] @ b
    private = n(4, 16, 4)
    full = views(k, k, t) if kind == "aligned" else z[:, None] @ private
    target = score([q, o], [full, v], x)
    pr = softmax(target, axis=-1)
    loss = lambda y: -(pr * log_softmax(y.astype(float), axis=-1)).sum(-1).mean()
    for m in ["MHA", "GQA2", "MQA", "gated", "mirror"]:
        mode = m
        start = time.perf_counter()
        model = [q, o, a, b, t] if m != "MQA" else [q, o, a, b]
        if kind == "private" and m in ("MHA", "GQA2"):
            model = [q, o, private, b]
        blob = pack(model)
        model = unpack(blob)
        cache = [z[:, None] @ w for w in model[2:4]]
        if m in ("MHA", "GQA2"):
            if len(model) == 5:
                cache[0] = views(cache[0], cache[0], model[4])
            if m == "GQA2":
                cache[0] = cache[0].reshape(128, 2, 2, 64, 4).mean(2)
            model = model[:4]
        payload = pack([y[0] for y in cache])
        prep = time.perf_counter() - start
        y = score(model, cache, x)
        np.testing.assert_allclose(
            score(
                unpack(blob)[: len(model)], [c[None] for c in unpack(payload)], x[:1]
            ),
            y[:1],
            atol=1e-6,
        )
        start = time.perf_counter()
        for _ in range(10):
            y = score(model, cache, x)
        wall = (time.perf_counter() - start) / 10
        if m == "gated":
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
            max_abs_vs_gated=diff,
            prep_s=prep,
            eval_s=wall,
            useful_MB_s=(len(payload) - 128) * 128 / wall / 1e6,
            macs=2560 + (1024 if m == "gated" else 0),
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
                                "max_abs_vs_gated",
                            ]
                        ]
                        for r in rows
                        if r["kind"] == k and r["mode"] == m
                    ],
                    0,
                ),
            )
