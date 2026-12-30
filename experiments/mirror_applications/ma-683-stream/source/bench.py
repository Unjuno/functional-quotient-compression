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


def decode(p):
    if len(p) == 1:
        return p[0]
    if p[0].ndim == 3:
        return p[0] @ p[1]
    return (p[0] @ p[1]).view(-1, 32, 16)


def build(m, t, x, y):
    if m == "shared":
        return lambda n: pack(t.mean(0, True))
    if m in ("full", "adapter", "native"):
        heads = torch.linalg.lstsq(x, y, driver="gelsd").solution
        allw = torch.cat([t, heads])
        if m == "full":
            return lambda n: pack(allw[:n])
        if m == "adapter":
            u, s, v = torch.linalg.svd(allw, full_matrices=False)
            return lambda n: pack(u[:n, :, :4] * s[:n, None, :4], v[:n, :4])
    r = 4 if m == "half" else 8
    b = torch.linalg.svd(t.flatten(1), full_matrices=False).Vh[:r]
    if m == "native":
        z = allw.flatten(1) @ b.T
    else:
        design = (x[:, None] @ b.view(r, 32, 16)).flatten(2).mT
        code = torch.linalg.lstsq(design, y.flatten(1), driver="gelsd").solution
        z = torch.cat([t.flatten(1) @ b.T, code])
    return lambda n: pack(z[:n], b)


def scan(x):
    h = torch.zeros_like(x[:, 0])
    states = []
    for u in x.unbind(1):
        h = 0.5 * h + u
        states.append(h)
    return torch.stack(states, 1)


def run(seed, kind):
    torch.manual_seed(seed)
    t = (rand(32, 8) @ rand(8, 512) / 8**0.5).view(32, 32, 16)
    if kind == "stress":
        t[16:] = rand(16, 32, 16)
    x = scan(rand(32, 320, 32))
    y = x @ t
    for m in ["full", "mirror", "half", "adapter", "shared", "native"]:
        start = time.perf_counter()
        save = build(m, t[:16], x[16:, :64], y[16:, :64])
        files = [save(n) for n in range(16, 33)]
        fit = time.perf_counter() - start
        old = x[:16, 64:] @ decode(load(files[0]))
        drift = max(
            float((x[:16, 64:] @ decode(load(f))[:16] - old).abs().max())
            for f in files[1:]
        )
        raw = files[-1]
        p = load(raw)
        out, e = timed(lambda: x[:, 64:] @ decode(p))
        err = (out - y[:, 64:]).square().sum((1, 2)) / y[:, 64:].square().sum((1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err[16:].mean()),
            old=float(err[:16].mean()),
            drift=drift,
            model=len(raw),
            delta=max(len(v) - len(u) for u, v in zip(files, files[1:])),
            mac=512,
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
