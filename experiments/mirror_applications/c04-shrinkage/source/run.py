import csv, hashlib, json, time, statistics, sys, os
from pathlib import Path
import numpy as np
import torch

torch.set_num_threads(1)


def plant(i, dev):
    if dev:
        return torch.randn(8640, 7)
    path = Path(os.environ["ETT"]) / f"ETTh{i}.csv"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == [
            "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
            "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
        ][i - 1]
    )
    return torch.tensor(
        np.loadtxt(
            path, delimiter=",", skiprows=8641, usecols=range(1, 8), max_rows=8640
        ),
        dtype=torch.float32,
    )


def tasks(x):
    w = x.T.reshape(84, 720).unfold(1, 120, 1)
    a = w[:, :, :96]
    z = (w - a.mean(-1, True)) / a.std(-1, correction=0, keepdim=True).clamp_min(0.01)
    idx = torch.rand(84, 313).argsort(1)[:, :256]
    fit = z[torch.arange(84)[:, None], idx]
    a, b = fit[:, :, :96], fit[:, :, 96:]
    t = a.transpose(1, 2)
    return (
        torch.linalg.solve(t @ a + 10 * torch.eye(96), t @ b),
        torch.linalg.solve(t @ a + 1000 * torch.eye(96), t @ b),
        z[:, 336::24, :96],
        z[:, 336::24, 96:],
    )


def encode(m, q):
    h = json.dumps([m, [(list(a.shape), a.numpy().dtype.str) for a in q]]).encode()
    assert len(h) <= 256
    return h.ljust(256) + b"".join(a.numpy().tobytes() for a in q)


def load(raw):
    m, meta = json.loads(raw[:256])
    i = 256
    p = []
    for shape, d in meta:
        end = i + int(np.prod(shape)) * np.dtype(d).itemsize
        p.append(torch.tensor(np.frombuffer(raw[i:end], d).reshape(shape)).float())
        i = end
    assert i == len(raw)
    return m, p


def decode(m, p):
    if m in ("base", "full", "ridge1000"):
        return p[0]
    if m == "base_dense":
        return p[0] + p[1] * p[2]
    z = p[0] + (p[1] @ p[2]).view(-1, 96, 24)
    if len(p) == 3:
        return z
    return z + p[-1] * (p[3] @ p[4] if len(p) == 6 else p[3])


def select(z, d, x, y):
    grid = torch.tensor([0.0, 0.125, 0.25, 0.5, 1.0])
    loss = torch.stack([((x @ (z + a * d)) - y).abs().mean((1, 2)) for a in grid])
    return grid[loss.argmin(0)][:, None, None]


def models(src, w, strong, x, y):
    base = src.mean(0)
    v = torch.linalg.svd((src - base).flatten(1), full_matrices=False).Vh[:2]

    def factors(b):
        return [base, (w - base).flatten(1) @ b.T, b]

    p = factors(v)
    z = decode("shared", p)
    yield "base", [base]
    yield "full", [w]
    yield "ridge1000", [strong]
    yield "shared", p
    yield "random", factors(torch.linalg.qr(torch.randn(2304, 2)).Q.T)
    yield "base_dense", [base, w - base, select(base, w - base, x, y)]
    d = w - z
    u, s, t = torch.linalg.svd(d, full_matrices=False)
    for m, q in [("rank", [u[:, :, :1] * s[:, None, :1], t[:, :1]]), ("dense", [d])]:
        delta = q[0] @ q[1] if m == "rank" else d
        for k, a in [
            ("one", torch.ones(1)),
            ("quarter", torch.tensor([0.25])),
            ("val", select(z, delta, x, y)),
        ]:
            yield m + "_" + k, p + q + [a]


def run(seed, dev):
    torch.manual_seed(seed)
    src = tasks(plant(1, dev))[0]
    w, strong, x, y = tasks(plant(2, dev))
    for mode, q in models(src, w, strong, x[:, :4], y[:, :4]):
        raw = encode(mode, q)
        m, p = load(raw)

        def fn():
            return x[:, 4:] @ decode(m, p)

        a = fn()
        assert torch.equal(a, x[:, 4:] @ decode(mode, q))
        ts = []
        for _ in range(15):
            start = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - start)
        err = (a - y[:, 4:]).abs().mean((1, 2))
        ref = (x[:, 4:] @ w - y[:, 4:]).abs().mean((1, 2))
        hist = (
            [int((p[-1] == v).sum()) for v in (0, 0.125, 0.25, 0.5, 1)]
            if p[-1].numel() == 84
            else []
        )
        yield dict(
            seed=seed,
            mode=m,
            mae=float(err.mean()),
            useful=int((err <= 1.02 * ref).sum()),
            model=len(raw),
            choices=json.dumps(hist),
            eval_s=statistics.median(ts),
            sha=hashlib.sha256(raw).hexdigest(),
        )


if __name__ == "__main__":
    stage = sys.argv[1]
    rows = [
        r
        for s in json.load(open("PROTOCOL.json"))[stage]
        for r in run(s, stage == "development")
    ]
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, fieldnames=rows[0])
            w.writeheader()
            w.writerows(rows)
