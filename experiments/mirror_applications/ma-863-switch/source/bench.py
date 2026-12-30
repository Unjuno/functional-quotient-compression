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


def chart(t):
    return torch.stack([(1 - t) ** 2, 2 * t * (1 - t), t**2], -1)


def get(m, p, k):
    if m == "full":
        return load(p[k])[0]
    if m == "resident":
        return p[0][k]
    if m == "lora":
        return p[0] + p[1][k] @ p[2][k]
    if m == "pca":
        return (p[0] + p[1][k] @ p[2]).view(128, 64)
    t = k / 63
    if m == "linear":
        return torch.lerp(p[0][0], p[0][1], t)
    return (1 - t) ** 2 * p[0][0] + 2 * t * (1 - t) * p[0][1] + t * t * p[0][2]


def play(m, p, ids, x, cache):
    prev = -1
    out = []
    for k, a in zip(ids, x):
        if not cache or k != prev:
            w = get(m, p, k)
        prev = k
        out.append(a @ w)
    return torch.stack(out)


def run(seed, kind):
    torch.manual_seed(seed)
    t = torch.linspace(0, 1, 64)
    z = chart(t)
    w = (z @ rand(3, 8192)).view(64, 128, 64)
    b = rand(*w.shape)
    if kind == "stress":
        w = w + 0.4 * b
    x = rand(256, 128)
    ids = torch.randint(64, (256,)).tolist()
    repeats = [k for k in ids[:32] for _ in range(8)]
    ref = play("resident", [w], ids, x, False)
    u = w.mean(0)
    d = (w - u).flatten(1)
    v = torch.linalg.svd(d, full_matrices=False).Vh[:2]
    a, s, h = torch.linalg.svd(w - u, full_matrices=False)
    l = torch.stack([1 - t, t], 1)
    for m, q in dict(
        full=[],
        resident=[w],
        mirror=[(torch.linalg.pinv(z) @ w.flatten(1)).view(3, 128, 64)],
        linear=[(torch.linalg.pinv(l) @ w.flatten(1)).view(2, 128, 64)],
        pca=[u.flatten(), d @ v.T, v],
        lora=[u, a[:, :, :2] * s[:, None, :2], h[:, :2]],
    ).items():
        if m == "full":
            p = [pack(r) for r in w]
            raw = b"".join(p)
        else:
            raw = pack(*q)
            p = load(raw)
        y, e = timed(lambda: play(m, p, ids, x, False))
        _, f = timed(lambda: play(m, p, repeats, x, False))
        o, g = timed(lambda: play(m, p, repeats, x, True))
        assert torch.equal(o, play(m, p, repeats, x, False))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=((y - ref).norm() / ref.norm()).item(),
            model=len(raw),
            mac=8192 * (1 + dict(mirror=3, pca=2, lora=2, linear=1).get(m, 0)),
            eval_s=e,
            repeat_s=f,
            cache_s=g,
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
