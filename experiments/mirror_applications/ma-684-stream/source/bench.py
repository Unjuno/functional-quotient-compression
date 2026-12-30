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


def read(p):
    if len(p) == 1:
        return p[0]
    h, d = p[:2]
    if len(p) == 3:
        h = h * p[2][:, None]
    return (h @ d).expand(4, 64, 128)


def write(p, j, y):
    h = p[0]
    if len(p) == 1:
        h[j, ::2] = y
    elif len(p) == 3:
        s = p[2][j]
        h[::2] += (y @ p[1].T - h[::2] * s) * s
    elif h.ndim == 2:
        h[::2] = y @ p[1].T
    else:
        h[j, ::2] = y @ p[1].T


def initialize(m, y, d, s):
    if m == "full":
        return [y.clone()]
    if m == "native":
        d = torch.linalg.svd(y.flatten(0, 1), full_matrices=False).Vh[:8]
    if m == "half":
        d = d[:4]
    z = y @ d.T
    if m == "sign":
        return [(z * s[:, None]).sum(0), d, s]
    if m == "unscoped":
        return [z[-1].clone(), d]
    return [z, d]


def run(seed, kind):
    torch.manual_seed(seed)
    d = torch.linalg.qr(rand(128, 8)).Q.T
    s = rand(4, 8).sign()
    t = rand(4, 96, 8) @ d if kind == "aligned" else rand(4, 96, 128)
    y = t[:, :64].clone()
    y[:, ::2] = t[:, 64:]
    for m in ["full", "mirror", "unscoped", "half", "sign", "native"]:
        start = time.perf_counter()
        p = initialize(m, t[:, :64], d, s)
        fit = time.perf_counter() - start
        leak = elapsed = 0
        for j in range(4):
            old = read(p).clone()
            start = time.perf_counter()
            write(p, j, t[j, 64:])
            elapsed += time.perf_counter() - start
            leak = max(leak, float((read(p) - old)[torch.arange(4) != j].abs().max()))
        raw = pack(*p)
        q = load(raw)
        out, e = timed(lambda: read(q))
        err = (out - y).norm(dim=-1) / y.norm(dim=-1)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            recall=float((err <= 0.05).float().mean()),
            leak=leak,
            model=len(raw),
            state=p[0].numel() * 4,
            mac=0 if m == "full" else p[1].numel(),
            sha=hashlib.sha256(raw).hexdigest(),
            fit_s=fit,
            write_s=elapsed,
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
