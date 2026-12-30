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


import os, zlib, types, struct
from torch import nn

root = Path(os.environ["SIEDD"]) / "src/SIEDD"
for name in ["SIEDD", "SIEDD.utils", "SIEDD.layers"]:
    mod = types.ModuleType(name)
    mod.__path__ = [str(root.joinpath(*name.split(".")[1:]))]
    sys.modules[name] = mod
from SIEDD.layers.batch import BatchLinear
from SIEDD.configs import QuantizationConfig


def head(n):
    return BatchLinear(32, 3, n, "sigmoid", "none", False, True, QuantizationConfig())


def encoder():
    return nn.Sequential(nn.Linear(30, 32), nn.GELU(), nn.Linear(32, 32), nn.GELU())


def coords():
    x = torch.cartesian_prod(*[torch.linspace(0, 1, n) for n in (11, 24, 32)])
    a = (x[:, :, None] * 2 ** torch.arange(5) * torch.pi).flatten(1)
    return torch.cat([a.sin(), a.cos()], 1)


def train(seed, y, tied):
    torch.manual_seed(seed)
    f = encoder()
    h = head(1 if tied else 12)
    opt = torch.optim.Adam([*f.parameters(), *h.parameters()], lr=0.01)
    x = coords()
    for _ in range(500):
        idx = torch.randint(len(x), (12, 128))
        loss = (
            (h(f(x[idx]), None, None) - y[torch.arange(12)[:, None], idx])
            .square()
            .mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    return f, torch.cat([h.weight, h.bias], 1).detach().flatten(1)


def serialize(f, h, m):
    t = torch.cat([a.detach().flatten() for a in f.parameters()])
    r = dict(mirror=3, rank1=1, rank6=6).get(m, 0)
    if r:
        u = h.mean(0)
        v = torch.linalg.svd(h - u, full_matrices=False).Vh[:r]
        t = torch.cat([t, u, v.flatten()])
        h = (h - u) @ v.T
    if m == "mean":
        h = h.mean(0, True)
    parts = [zlib.compress(a.half().numpy().tobytes(), 9) for a in [t, *h]]
    return struct.pack(
        "<15I", r, len(parts), *[len(b) for b in parts], *([0] * (13 - len(parts)))
    ).ljust(128) + b"".join(parts)


def openbank(raw):
    r, n, *sizes = struct.unpack("<15I", raw[:60])
    starts = np.cumsum([128] + sizes[:n])

    def read(i):
        return torch.tensor(
            np.frombuffer(zlib.decompress(raw[starts[i] : starts[i + 1]]), "f2")
        ).float()

    t = read(0)
    f = encoder().requires_grad_(False)
    for a in f.parameters():
        a.copy_(t[: a.numel()].view_as(a))
        t = t[a.numel() :]

    def fetch(i):
        x = read(1 + i % (n - 1))
        return (t[:99] + x @ t[99:].view(r, 99) if r else x).view(33, 3)

    return f, fetch, sizes[0] + 128


def render(f, w, x):
    return (f(x) @ w[:32] + w[32]).sigmoid()


def run(seed, kind):
    torch.manual_seed(seed)
    if seed == 947000:
        y = torch.rand(132, 768, 3)
    else:
        raw = Path(os.environ["VIDEO"]).read_bytes()
        assert (
            hashlib.sha256(raw).hexdigest()
            == "ebb4c92a71f5a023b982e0eee19e062e04abccb13a63d352f45f52ec134ce872"
        )
        y = torch.tensor(np.frombuffer(raw, "uint8")).view(132, 768, 3) / 255
    if kind == "stress":
        y = y.view(11, 12, 768, 3).transpose(0, 1)
    y = y.reshape(12, -1, 3)
    x = coords()
    ids = torch.randint(132, (24,)).tolist()
    for m in ["full", "mirror", "mean", "rank1", "rank6", "shared"]:
        if m in ("full", "shared"):
            start = time.perf_counter()
            f, h = train(seed, y, m == "shared")
            fit = time.perf_counter() - start
        start = time.perf_counter()
        raw = serialize(f, h, m)
        coding = time.perf_counter() - start
        g, get, common = openbank(raw)
        out = torch.stack([render(g, get(i), x) for i in range(12)])

        def seek():
            return torch.stack(
                [render(g, get(k // 11), x.view(11, 768, 30)[k % 11]) for k in ids]
            )

        z, e = timed(seek)
        torch.testing.assert_close(z, out.view(132, 768, 3)[ids])
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(-10 * (out - y).square().mean().log10()),
            model=len(raw),
            common=common,
            group=(len(raw) - common) / 12,
            fit_s=fit,
            code_s=coding,
            eval_s=e,
            sha=hashlib.sha256(raw).hexdigest(),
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
