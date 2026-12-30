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
        np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 8), max_rows=8640),
        dtype=torch.float32,
    )


def tasks(x):
    w = x.T.reshape(84, 720).unfold(1, 120, 1)
    a = w[:, :, :96]
    z = (w - a.mean(-1, True)) / a.std(-1, correction=0, keepdim=True).clamp_min(0.01)
    idx = torch.rand(84, 409).argsort(1)[:, :256]
    fit = z[torch.arange(84)[:, None], idx]
    a, b = fit[:, :, :96], fit[:, :, 96:]
    t = a.transpose(1, 2)
    return (
        torch.linalg.solve(t @ a + 10 * torch.eye(96), t @ b),
        z[:, 432::24, :96],
        z[:, 432::24, 96:],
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
    if m in ("full", "half"):
        return p[0]
    if m == "int8":
        return p[0] * p[1]
    k, r = map(int, m.replace("random", "4").split("+"))
    z = p[0]
    if k:
        z = z + (p[1] @ p[2]).view(-1, 96, 24)
    if r:
        z = z + p[-2] @ p[-1]
    return z


def models(src, w):
    base = src.mean(0)
    d = w - base
    v = torch.linalg.svd((src - base).flatten(1), full_matrices=False).Vh
    yield "full", [w], 0
    yield "half", [w.half()], 0
    s = w.abs().amax((1, 2), keepdim=True).clamp_min(1e-8) / 127
    yield "int8", [(w / s).round().to(torch.int8), s], 0
    for k in (0, 2, 4, 8, "random"):
        p = [base]
        e = d
        n = 4 if k == "random" else k
        if k:
            b = torch.linalg.qr(torch.randn(2304, 4)).Q.T if k == "random" else v[:k]
            c = d.flatten(1) @ b.T
            p.extend([c, b])
            e = d - (c @ b).view_as(d)
        u, s, t = torch.linalg.svd(e, full_matrices=False)
        for r in [1] if k == "random" else [0, 1, 2, 4]:
            yield (
                f"{k}+{r}",
                p + ([u[:, :, :r] * s[:, None, :r], t[:, :r]] if r else []),
                84 * 2304 * (r + n),
            )


def run(seed, dev):
    torch.manual_seed(seed)
    src = tasks(plant(1, dev))[0]
    w, x, y = tasks(plant(2, dev))
    ref = (x @ w - y).abs().mean((1, 2))
    for mode, params, mac in models(src, w):
        raw = encode(mode, params)
        m, p = load(raw)
        assert m == mode

        def fn():
            return x @ decode(m, p)

        a = fn()
        assert torch.equal(a, x @ decode(mode, [v.float() for v in params]))
        ts = []
        for _ in range(15):
            start = time.perf_counter()
            fn()
            ts.append(time.perf_counter() - start)
        err = (a - y).abs().mean((1, 2))
        yield dict(
            seed=seed,
            mode=m,
            mae=float(err.mean()),
            useful=int((err <= 1.02 * ref).sum()),
            model=len(raw),
            mac=mac + 84 * 8 * 2304,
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
