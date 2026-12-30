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


def chart(m):
    u = torch.tensor(
        [[i / 4, j / 4, 1 - (i + j) / 4] for i in range(5) for j in range(5 - i)]
        + [[1 / 3] * 3]
    )
    return u if m == "simplex" else torch.cat([u.square(), 2 * u * u.roll(1, 1)], 1)


def decode(m, p):
    if m in ("mirror", "simplex"):
        return chart(m) @ p[0]
    if m == "pca":
        return p[0] + p[1] @ p[2]
    if m == "swag":
        g = torch.Generator().manual_seed(7)
        return (
            p[0]
            + (rand(16, 96, generator=g) * p[1] + rand(16, 4, generator=g) @ p[2])
            / 2**0.5
        )
    return p[0]


def fit(x, y):
    ids = torch.randint(256, (16, 256))
    w = torch.zeros(17, 24, 4)
    hist = []
    for t in range(160):
        k = torch.cat([ids, torch.arange(256)[None]])
        idx = k[:, torch.randint(256, (32,))]
        a = x[idx]
        w -= 0.3 * a.transpose(1, 2) @ ((a @ w).softmax(-1) - y[idx]) / 32
        if t >= 80:
            hist.append(w[-1].clone())
    h = torch.stack(hist).flatten(1)
    return w[:16].flatten(1), [h.mean(0), h.std(0), (h[-4:] - h.mean(0)) / 3**0.5]


def run(seed, kind):
    torch.manual_seed(seed)
    t = rand(24, 4) / 3
    x = rand(256, 24)
    y = torch.multinomial((x @ t).softmax(1), 1).flatten()
    w, s = fit(x, torch.eye(4)[y])
    u = w.mean(0, True)
    v = torch.linalg.svd(w - u, full_matrices=False).Vh[:4]
    a = rand(4096, 24) * (1 if kind == "aligned" else 2)
    b = torch.multinomial((a @ t).softmax(1), 1).flatten()
    models = dict(full=[w], soup=[u], swag=s, pca=[u, (w - u) @ v.T, v])
    for m in ("mirror", "simplex"):
        models[m] = [torch.linalg.pinv(chart(m)) @ w]
    for m, q in models.items():
        raw = pack(*q)
        p = load(raw)
        z, e = timed(lambda: (a @ decode(m, p).view(-1, 24, 4)).softmax(-1))
        pred = z.argmax(-1)
        d = (pred[:, None] != pred[None]).float().mean() * len(z) / max(1, len(z) - 1)
        prob = z.mean(0)
        conf, label = prob.max(1)
        acc = (label == b).float()
        ece = sum(
            (acc - conf)[(conf * 10).long().clamp_max(9) == i].sum().abs()
            for i in range(10)
        ) / len(b)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=-prob[torch.arange(len(b)), b].log().mean().item(),
            ece=ece.item(),
            div=d.item(),
            accuracy=acc.mean().item(),
            model=len(raw),
            mac=len(z) * 4096 * 96
            + 1536 * dict(mirror=6, simplex=3, pca=4, swag=4).get(m, 0),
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
