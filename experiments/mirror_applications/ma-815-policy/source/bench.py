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


def fit(source, x, y, m):
    if m == "coupling":
        return [torch.linalg.pinv(x[:, :, :8]) @ y[:, :, 8:]]
    if m in ("mirror", "native"):
        b = torch.linalg.svd(source.flatten(1), full_matrices=False).Vh[:4]
    if m == "mirror":
        design = (x[:, None] @ b.view(4, 16, 16)).flatten(2).mT
        return [(torch.linalg.pinv(design) @ y.flatten(1)[:, :, None]).squeeze(-1), b]
    a = torch.linalg.pinv(x) @ y
    if m == "full":
        return [a]
    if m == "native":
        return [a.flatten(1) @ b.T, b]
    if m == "option":
        return [torch.cdist(a.flatten(1), source.flatten(1)).argmin(1).float(), source]
    u, s, v = torch.linalg.svd(a)
    return [torch.cat([u[:, :, :2] * s[:, None, :2], v[:, :2].mT], 2)]


def run_policy(p, m, x, d):
    a = p[0]
    if m in ("mirror", "native"):
        a = (a @ p[1]).view(-1, 16, 16)
    if m == "option":
        a = p[1][a.long()]
    for _ in range(8):
        if m == "coupling":
            r = torch.cat([torch.zeros_like(x[:, :, :8]), x[:, :, :8] @ a], 2)
        elif m == "lora":
            r = (x @ a[:, :, :2]) @ a[:, :, 2:].mT
        else:
            r = x @ a
        x = x - 0.5 * (x + r) + 0.5 * (x @ d)
    return x


def run(seed, kind):
    torch.manual_seed(seed)
    t = (rand(48, 4) @ rand(4, 256) / 16).view(48, 16, 16)
    d = t[32:] if kind == "aligned" else rand(16, 16, 16) / 8
    x = rand(16, 64, 16)
    y = x @ d
    start = rand(16, 128, 16)
    for m in ["full", "mirror", "lora", "option", "coupling", "native"]:
        p, f = timed(lambda: fit(t[:32], x, y, m))
        raw = pack(*p)
        delta = len(raw) - len(pack(p[0][:-1], *p[1:]))
        q = load(raw)
        out, e = timed(lambda: run_policy(q, m, start, d))
        err = out.square().mean(2).sqrt()
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            success=float((err <= 0.02).float().mean()),
            useful=int(((err <= 0.02).float().mean(1) >= 0.95).sum()),
            model=len(raw),
            delta=delta,
            mac=64 if m in ("coupling", "lora") else 256,
            sha=hashlib.sha256(raw).hexdigest(),
            fit_s=f,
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
