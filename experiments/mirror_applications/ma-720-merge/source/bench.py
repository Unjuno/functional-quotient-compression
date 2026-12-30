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


def build(w, d, m):
    mask = torch.zeros(24)
    if m == "full":
        return pack(w, mask, d)
    if m == "increment":
        return pack(w, mask, d, w.clone())
    b = torch.linalg.svd(d, full_matrices=False).Vh[: 2 if m == "half" else 4]
    return pack(w, mask, d @ b.T, b, *([torch.zeros(4)] if m == "codeadd" else []))


def materialize(p, m):
    w, s, z = p[:3]
    if m == "increment":
        return p[-1]
    if m == "full":
        return w + s @ z
    return w + (p[-1] if m == "codeadd" else s @ z) @ p[3]


def toggle(p, m, j, sign):
    p[1][j] += sign
    if m in ("increment", "codeadd"):
        p[-1].add_(p[2][j], alpha=sign)


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(1024)
    d = 0.2 * (rand(24, 4) @ rand(4, 1024) / 2 if kind == "aligned" else rand(24, 1024))
    perm = rand(24, 32).argsort(1)
    rows = torch.arange(24)[:, None]
    rawd = d.view(24, 32, 32)[rows, perm]
    aligned = rawd[rows, perm.argsort(1)].flatten(1)
    x = rand(64, 32)
    base = x @ w.view(32, 32)
    batches = [torch.randperm(24)[:6] for _ in range(128)]
    orders = [b[torch.randperm(6)] for b in batches]
    for m in ["full", "mirror", "half", "increment", "codeadd", "unaligned"]:
        raw = build(w, rawd.flatten(1) if m == "unaligned" else aligned, m)
        p = load(raw)
        err = []
        drift = []
        flip = []
        elapsed = 0
        for plus, minus in zip(batches, orders):
            for ids, sign in [(plus, 1), (minus, -1)]:
                start = time.perf_counter()
                for j in ids:
                    toggle(p, m, j, sign)
                y = x @ materialize(p, m).view(32, 32)
                elapsed += time.perf_counter() - start
                if sign == 1:
                    target = x @ d[ids].sum(0).view(32, 32)
                    err.append(float((y - base - target).norm() / target.norm()))
                else:
                    drift.append(float((y - base).abs().max()))
                    flip.append(float((y.argmax(1) != base.argmax(1)).float().mean()))
        assert not p[1].any()
        _, e = timed(lambda: x @ materialize(p, m).view(32, 32))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=statistics.mean(err),
            drift=max(drift),
            flip=max(flip),
            model=len(raw),
            mac=65536,
            sha=hashlib.sha256(raw).hexdigest(),
            cycle_s=elapsed / 128,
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
