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


i, j = torch.cartesian_prod(torch.arange(8), torch.arange(8)).T
seen = (j - i) % 8 >= 2


def fit(t, m):
    if m == "full":
        return [t]
    if m == "shared":
        return [t[seen].mean(0)]
    a, b = torch.eye(8)[i], torch.eye(8)[j]
    x = a if m == "task" else b if m == "role" else torch.cat([a, b], 1)
    v = t[seen]
    z = torch.linalg.pinv(x[seen]) @ (v.log() if m == "mirror" else v)
    return [z.exp() if m == "mirror" else z]


def decode(z, m):
    if m == "full":
        return z
    if m == "shared":
        return z.expand(64, 4)
    if m in ("task", "role"):
        return z[i if m == "task" else j]
    return z[i] * z[j + 8] if m == "mirror" else z[i] + z[j + 8]


def evolve(x, g, w):
    for _ in range(20):
        h = sum(x.roll(d, k) for d in (-1, 1) for k in (1, 2)) / 4
        x = 0.5 * x + 0.5 * torch.tanh((torch.cat([x, h], -1) @ w) * g + 0.2)
    return x


def run(seed, kind):
    torch.manual_seed(seed)
    t = 0.3 * (rand(8, 4)[i] + rand(8, 4)[j])
    if kind == "stress":
        t = 0.42 * rand(64, 4)
    t = t.exp()
    w = 0.3 * rand(8, 4)
    idx = torch.arange(8)[:, None, None] * 8 + torch.randint(8, (8, 16, 16))
    x = rand(8, 16, 16, 4)
    y = evolve(x, t[idx], w)
    for m in ["full", "mirror", "add", "task", "role", "shared"]:
        raw = pack(w, *fit(t, m))
        a, z = load(raw)
        out, e = timed(lambda: evolve(x, decode(z, m)[idx], a))

        def err(mask):
            return float((out - y)[mask].norm() / y[mask].norm())

        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=err(~seen[idx]),
            observed=err(seen[idx]),
            model=len(raw),
            mac=20 * 2048 * 32,
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=e,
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
