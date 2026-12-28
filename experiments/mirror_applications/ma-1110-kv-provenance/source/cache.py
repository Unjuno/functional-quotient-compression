import numpy as np, io, sys, json, csv, hashlib
from time import perf_counter as now
from pathlib import Path

S = 32**0.5


def world(seed):
    r = np.random.default_rng(seed)

    def rand(*shape):
        return r.standard_normal(shape)

    return (
        dict(
            embed=rand(32, 32),
            head=rand(32, 32) / S,
            w=np.linalg.qr(rand(2, 4, 32, 32))[0],
            f=rand(4, 2, 4, 32, 2) / S,
        ),
        r.integers(32, size=128, dtype=np.uint8),
        r.integers(32, size=(64, 2)),
    )


def soft(z):
    e = np.exp(z - z.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def adapt(x, a, b):
    return x + (x @ a) @ b.T


def pre(model, tokens, agent=None):
    x = model["embed"][tokens]
    states = []
    cache = []
    for i, (q, k, v, o) in enumerate(model["w"]):
        states.append(x)
        Q, K, V = x @ q, x @ k, x @ v
        if agent is not None:
            a, b, c, d = model["f"][agent, i]
            K = adapt(K, a, b)
            V = adapt(V, c, d)
        cache.append(np.stack([K, V]))
        logits = Q @ K.T / S
        logits[np.triu_indices(len(x), 1)] = -np.inf
        x = x + (soft(logits) @ V) @ o
    return np.stack(cache), np.stack(states + [x])


def build(model, tokens, m):
    if m == "wrong":
        tokens = np.roll(tokens, 1)
    state = dict(ids=tokens, method=np.array(m, dtype="S16"))
    if m in ("native", "wrong", "hybrid"):
        state["private"] = np.stack(
            [pre(model, tokens, i)[0][int(m == "hybrid") :] for i in range(4)]
        )
    if m in ("view", "latent", "hybrid"):
        state["shared"] = pre(model, tokens)[0][: 1 if m == "hybrid" else 2].copy()
    if m == "latent":
        state["latent"] = np.stack([state["shared"] @ f[:, ::2] for f in model["f"]])
    return state


def forward(model, state, m, agent, token):
    x = model["embed"][token]
    for i, (q, k, v, o) in enumerate(model["w"]):
        a, b, c, d = model["f"][agent, i]
        Q, K, V = x @ q, x @ k, x @ v
        if m in ("native", "wrong") or (m == "hybrid" and i == 1):
            keys, values = state["private"][agent, i - int(m == "hybrid")]
            scores = keys @ Q
            last = adapt(K, a, b) @ Q
            prob = soft(np.append(scores, last) / S)
            h = prob[:-1] @ values + prob[-1] * adapt(V, c, d)
        elif m == "latent":
            keys, values = state["shared"][i]
            lk, lv = state["latent"][agent, i]
            scores = keys @ Q + lk @ (b.T @ Q)
            prob = soft(np.append(scores, adapt(K, a, b) @ Q) / S)
            h = prob[:-1] @ values + (prob[:-1] @ lv) @ d.T + prob[-1] * adapt(V, c, d)
        else:
            keys, values = state["shared"][i]
            query = adapt(Q, b, a)
            prob = soft(np.append(keys @ query, K @ query) / S)
            h = adapt(prob[:-1] @ values + prob[-1] * V, c, d)
        x = x + h @ o
    return x @ model["head"]


def codec(data):
    f = io.BytesIO()
    np.savez(f, **data)
    blob = f.getvalue()
    with np.load(io.BytesIO(blob), allow_pickle=False) as z:
        out = {k: z[k] for k in z.files}
    assert all(np.array_equal(out[k], v) for k, v in data.items())
    return out, len(blob), hashlib.sha256(blob).hexdigest()


def run(seed):
    model, ids, probes = world(seed)
    model, size, mh = codec(model)
    base = pre(model, ids)[1]
    divergence = np.mean(
        [
            [
                np.linalg.norm(a - b) / np.linalg.norm(b)
                for a, b in zip(pre(model, ids, i)[1], base)
            ]
            for i in range(4)
        ],
        axis=0,
    )
    rows = []
    for m in ["native", "latent", "view", "hybrid", "wrong"]:
        start = now()
        state = build(model, ids, m)
        build_s = now() - start
        state, cost, h = codec(state)
        output = []
        times = []
        for j, (token, target) in enumerate(probes):
            start = now()
            y = forward(model, state, m, j % 4, token)
            times.append(now() - start)
            output.append(y)
        logits = np.stack(output)
        if m == "native":
            ref = logits
        if m == "latent":
            latent = logits
        error = np.max(abs(logits - ref))
        rows.append(
            dict(
                seed=seed,
                method=m,
                error=error,
                exact=bool(error <= 1e-9),
                latent_gap=np.max(abs(logits - latent)) if m == "view" else "",
                nll=-np.log(soft(logits)[np.arange(64), probes[:, 1]]).mean(),
                bytes=size + cost,
                cache=cost,
                model=size,
                build_s=build_s,
                p95_us=np.percentile(times, 95) * 1e6,
                wall_s=sum(times),
                examples=64,
                updates=0,
                layer1=divergence[0],
                layer2=divergence[1],
                final=divergence[2],
                mac=2 * (4 * 1024 + 129 * 64 + 256)
                + 1024
                + (2 * (128 * 4 + 128) if m == "latent" else 0),
                model_hash=mh,
                cache_hash=h,
                times=json.dumps(times),
            )
        )
    return rows


def decision(rows):
    return "NOT ESTABLISHED"


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        rows.extend(run(seed))
        print(seed, decision(rows), flush=True)
        Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
