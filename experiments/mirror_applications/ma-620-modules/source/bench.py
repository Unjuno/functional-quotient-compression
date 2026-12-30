import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)


def keys(m, seed):
    g = torch.Generator().manual_seed(seed)

    def signs():
        return torch.randint(2, (1024, 8), generator=g).float() * 2 - 1

    s = signs()
    if m == "map":
        return torch.diag_embed(s)
    if m == "hadamard":
        h = torch.ones(1, 1)
        for _ in range(3):
            h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        return s[:, :, None] * h * signs()[:, None, :] / 8**0.5
    return s[:, :, None] * torch.eye(8)[torch.rand(1024, 8, generator=g).argsort(1)]


def pack(m, a, b, c, n, seed):
    raw = (
        json.dumps([m, n, seed, 1024, 16, 8]).encode().ljust(128)
        + a.numpy().tobytes()
        + b.numpy().tobytes()
    )
    if m == "int8":
        s = c.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
        return (
            raw + s.numpy().tobytes() + (c / s).round().numpy().astype("i1").tobytes()
        )
    if m not in ("raw", "half"):
        c = (c[:, None] @ keys(m, seed)).reshape(n, -1, 8).sum(0)
    return raw + c.numpy().astype("f2" if m == "half" else "f").tobytes()


def load(raw):
    m, n, seed, *_ = json.loads(raw[:128])
    a, b = torch.tensor(np.frombuffer(raw, "f", 256, 128)).split(128)
    data = raw[1152:]
    if m == "int8":
        s = torch.tensor(np.frombuffer(data, "f", 1024))[:, None]
        z = torch.tensor(np.frombuffer(data, "i1", offset=4096)).reshape(-1, 8)

        def read():
            return s * z
    else:
        z = torch.tensor(np.frombuffer(data, "f2" if m == "half" else "f")).reshape(
            -1, 8
        )
        if m in ("raw", "half"):

            def read():
                return z.float()
        else:
            inv = keys(m, seed).transpose(1, 2)

            def read():
                y = (z.repeat(n, 1)[:, None] @ inv).squeeze(1)
                return y / n if m == "shrink" else y

    return a.reshape(16, 8), b.reshape(8, 16), read


def interpret(x, a, b, c):
    return ((x @ a) * c[:, None]).tanh() @ b


def timed(f):
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        f()
        ts.append(time.perf_counter() - start)
    return statistics.median(ts)


def run(seed, kind):
    torch.manual_seed(seed)
    a, b, c, x = (
        torch.randn(16, 8) / 4,
        torch.randn(8, 16) / 3,
        torch.randn(1024, 8),
        torch.randn(1024, 32, 16),
    )
    target = interpret(x, a, b, c)
    for m in ["raw", "half", "int8", "mirror", "map", "hadamard", "shrink"]:
        raw = pack(m, a, b, c, 2 if kind == "aligned" else 4, seed + 7)
        u, v, read = load(raw)
        z = read()
        y = interpret(x, u, v, z)
        err = (y - target).square().sum((1, 2))
        scale = target.square().sum((1, 2))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.sum() / scale.sum()),
            corruption=float((z - c).square().mean() / c.square().mean()),
            verified=int((err / scale <= 0.05).sum()),
            model=len(raw),
            code=len(raw) - 1152,
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=timed(lambda: interpret(x, u, v, read())),
            route_s=timed(read),
            mac=256,
            unbinding_mac=0 if m in ("raw", "half", "int8") else 64,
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
