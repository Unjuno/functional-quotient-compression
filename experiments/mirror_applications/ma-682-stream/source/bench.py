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


def allocate(m, t, base, scale):
    if m == "full":
        return pack(t)
    delta = t - base
    score = (delta * scale).square()
    if m == "uniform":
        idx = (score.topk(6).indices + 64 * torch.arange(8)[:, None]).flatten()
    else:
        if m == "magnitude":
            score = delta.square()
        if m == "safe":
            score[:, :8] += 1000 * (delta[:, :8] != 0)
        if m == "mirror":
            for s in range(8):
                loss = score[s, :8]
                order = loss.argsort(descending=True)
                remaining = loss.sum().item()
                for j in order:
                    if remaining <= 0.64:
                        break
                    remaining -= float(loss[j])
                    score[s, j] += 1000
        idx = score.flatten().topk(48).indices
    return pack(base, idx.float(), delta.flatten()[idx])


def decode(p):
    if len(p) == 1:
        return p[0]
    b, i, v = p
    a = b.repeat(8, 1)
    a.view(-1)[i.long()] += v
    return a


def run(seed, kind):
    torch.manual_seed(seed)
    base = torch.ones(64)
    base[:8] = torch.linspace(0.3, 0.6, 8)
    t = base.repeat(8, 1)
    for s in range(8):
        t[s, : s + 1] = 0
    t[:, 8:24] += rand(8, 16) * 0.65
    scale = torch.ones_like(t)
    if kind == "aligned":
        scale[:, 8:] = torch.linspace(0.5, 2, 8)[:, None]
    x = rand(8, 1024, 64) * scale[:, None]
    x0 = x.clone()
    x0[:, :, :8] = 0
    y = x * t[:, None]
    for m in ["uniform", "magnitude", "utility", "safe", "mirror", "full"]:
        start = time.perf_counter()
        raw = allocate(m, t, base, scale)
        fit = time.perf_counter() - start
        a = decode(load(raw))
        out, e = timed(lambda: x * a[:, None])
        leak = ((out - x0 * a[:, None]) * (t == 0)[:, None]).square().mean((1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((out - y).square().mean()),
            leak=float(leak.max()),
            counts=(a != base).sum(1).tolist(),
            model=len(raw),
            mul=64,
            sha=hashlib.sha256(raw).hexdigest(),
            fit_s=fit,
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
