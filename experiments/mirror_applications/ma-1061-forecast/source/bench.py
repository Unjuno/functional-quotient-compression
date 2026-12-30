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


from torch import nn
import os, functools

F = nn.functional
levels = torch.tensor([0.1, 0.5, 0.9])


def plant(n, dev):
    if dev:
        return rand(14400, 7)
    path = Path(os.environ["ETT"]) / f"ETTh{n}.csv"
    assert (
        hashlib.sha256(path.read_bytes()).hexdigest()
        == [
            "f18de3ad269cef59bb07b5438d79bb3042d3be49bdeecf01c1cd6d29695ee066",
            "a3dc2c597b9218c7ce1cd55eb77b283fd459a1d09d753063f944967dd6b9218b",
        ][n - 1]
    )
    return torch.tensor(
        np.loadtxt(path, delimiter=",", skiprows=1, usecols=range(1, 8)),
        dtype=torch.float32,
    )


def windows(x, start, end):
    return x[start - 96 : end].unfold(0, 192, 24).reshape(-1, 192)


def norm(x):
    a = x.mean(1, True)
    b = x.std(1, keepdim=True).clamp_min(0.001)
    return (x - a) / b, a, b


def split(x):
    t = F.avg_pool1d(F.pad(x[:, None], (12, 12), mode="replicate"), 25, 1)[:, 0]
    return torch.cat([x - t, t], 1)


class Patch(nn.Module):
    def __init__(self):
        super().__init__()
        self.pos = nn.Parameter(rand(6, 16) * 0.1)
        self.enc = nn.TransformerEncoderLayer(16, 2, 32, 0, batch_first=True)
        self.head = nn.Linear(96, 96)

    def forward(self, x):
        return self.head(self.enc(x.view(-1, 6, 16) + self.pos).flatten(1))


def predict(m, p, x):
    if m == "seasonal":
        return x[:, -24:].repeat(1, 4)
    if m == "patch":
        return p(x)
    if m != "linear":
        x = split(x)
    if len(p) == 3:
        return (x @ p[0]) @ p[1] + p[2]
    return F.linear(x, *p)


@functools.lru_cache(None)
def train(seed):
    torch.manual_seed(seed)
    d = plant(1, seed == 1061000)
    allx = d[:8640].unfold(0, 192, 1).reshape(-1, 192)
    cal = windows(d, 8640, 11520)
    out = {}
    for m in ["linear", "dense", "patch"]:
        torch.manual_seed(seed)
        f = Patch() if m == "patch" else nn.Linear(192 if m == "dense" else 96, 96)
        opt = torch.optim.Adam(f.parameters(), lr=0.003)
        for _ in range(500):
            a = allx[torch.randint(len(allx), (128,))]
            x, u, b = norm(a[:, :96])
            loss = (
                (f(split(x) if m == "dense" else x) - (a[:, 96:] - u) / b)
                .square()
                .mean()
            )
            opt.zero_grad()
            loss.backward()
            opt.step()
        out[m] = list(f.requires_grad_(False).parameters())
    w, b = out["dense"]
    u, s, v = torch.linalg.svd(w, full_matrices=False)
    for m, r in [("mirror", 8), ("rank16", 16)]:
        out[m] = [v[:r].T, (u[:, :r] * s[:r]).T, b]
    out["seasonal"] = []
    return out, cal


def run(seed, kind):
    out, cal = train(seed)
    d = plant(1 if kind == "aligned" else 2, seed == 1061000)
    a = windows(d, 11520, 14400)
    scale = (d[24:11520] - d[:11496]).abs().mean(0).repeat(len(a) // 7).clamp_min(0.001)
    for m, q in out.items():

        def build(weights):
            if m != "patch":
                return weights
            f = Patch().eval().requires_grad_(False)
            for w, t in zip(f.parameters(), weights):
                w.copy_(t)
            return f

        x, u, b = norm(cal[:, :96])
        res = (cal[:, 96:] - u) / b - predict(m, build(q), x)
        adj = torch.quantile(res, levels, dim=0)
        raw = pack(*q, adj)
        *w, h = load(raw)
        p = build(w)

        def fn():
            x, u, b = norm(a[:, :96])
            return u + b * (predict(m, p, x) + h[:, None])

        y, e = timed(fn)
        metrics = {}
        for n in (24, 48, 96):
            truth = a[:, 96 : 96 + n]
            err = truth - y[:, :, :n]
            metrics[f"w{n}"] = float(
                2
                * ((levels[:, None, None] - (err < 0).float()) * err).mean()
                / truth.abs().mean()
            )
            metrics[f"m{n}"] = float((err[1].abs().mean(1) / scale).mean())
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=metrics["w96"],
            model=len(raw),
            eval_s=e,
            sha=hashlib.sha256(raw).hexdigest(),
            **metrics,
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
