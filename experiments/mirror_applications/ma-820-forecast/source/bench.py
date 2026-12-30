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


i, j = torch.cartesian_prod(torch.arange(16), torch.arange(12)).T
seen = (i + j) % 4 != 0


def fit(t, m):
    if m == "shared":
        return t[seen].mean(0, True)
    a, b = torch.eye(16)[i], torch.eye(12)[j]
    x = a if m == "system" else b if m == "regime" else torch.cat([a, b], 1)
    v = t[seen]
    return torch.linalg.pinv(x[seen]) @ (
        v.clamp_min(0.01).log() if m == "mirror" else v
    )


def equilibrium(p, m):
    if m in ("full", "shared"):
        return p
    if m == "system":
        return p[i]
    if m == "regime":
        return p[j]
    u = p[i] + p[j + 16]
    return u.exp() if m == "mirror" else u


def forecast(p, m, x):
    a, z = p
    t = equilibrium(z, m)[:, None]
    return torch.stack([t + (x - t) * a**h for h in [1, 4, 16]])


def run(seed, kind):
    torch.manual_seed(seed)
    a = torch.tensor([0.75])
    v = 0.45 * (rand(16, 8)[i] + rand(12, 8)[j])
    r = rand(192, 8)
    t = (v if kind == "aligned" else v + 0.6 * r).exp()
    u = rand(192, 32, 8)
    y = a * u + (1 - a) * t[:, None] + 0.02 * rand(192, 32, 8)
    est = ((y - a * u) / (1 - a)).mean(1)
    x = rand(192, 32, 8)
    ref = forecast([a, t], "full", x)
    for m in ["full", "mirror", "add", "system", "regime", "shared"]:
        raw = pack(a, t if m == "full" else fit(est, m))
        p = load(raw)
        out, e = timed(lambda: forecast(p, m, x))

        def err(mask):
            return (
                (out - ref)[:, mask].flatten(1).norm(dim=1)
                / ref[:, mask].flatten(1).norm(dim=1)
            ).tolist()

        s, f, l = err(~seen)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=l,
            first=s,
            four=f,
            observed=err(seen)[-1],
            model=len(raw),
            mul=3 * x.numel(),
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
