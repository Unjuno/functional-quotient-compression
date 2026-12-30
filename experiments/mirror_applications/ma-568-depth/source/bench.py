import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def runnet(x, b, w):
    hs = []
    scores = []
    paths = []
    rows = torch.arange(len(x))[:, None]
    for j in range(6):
        hs.append(x)
        s = x @ w[j]
        scores.append(s)
        ix = s.topk(8).indices
        paths.append(torch.zeros_like(s, dtype=torch.long).scatter_(1, ix, 1))
        v = x[rows, ix]
        x = x.clone()
        x[rows, ix] = v + 0.35 * (v @ b[j]).tanh()
    return x, torch.stack(paths), torch.stack(hs), torch.stack(scores)


def init(m):
    if m == "tied":
        return [torch.zeros(1, 24)]
    if m in ("untied", "half"):
        return [torch.zeros(6, 24)]
    k = 3 if m == "rank3" else 2
    return [rand(6, k) * 0.1, torch.zeros(k, 24)] + (
        [torch.zeros(1, 24)] if m == "mirror" else []
    )


def weight(p):
    if len(p) == 1:
        return p[0].expand(6, 24)
    return p[0] @ p[1] + (p[2] if len(p) == 3 else 0)


def pack(m, b, p):
    return (
        json.dumps([m, 6, 24, 16, 8, 0.35, [list(t.shape) for t in p]])
        .encode()
        .ljust(128)
        + b.numpy().tobytes()
        + b"".join(
            t.detach().numpy().astype("f2" if m == "half" else "f").tobytes() for t in p
        )
    )


def load(raw):
    m, l, d, *_, shapes = json.loads(raw[:128])
    n = l * d * d
    b = torch.tensor(np.frombuffer(raw, "f", n, 128)).reshape(l, d, d)
    z = torch.tensor(
        np.frombuffer(raw, "f2" if m == "half" else "f", offset=128 + 4 * n)
    ).float()
    return b, weight(
        [
            t.reshape(s)
            for t, s in zip(z.split([int(np.prod(s)) for s in shapes]), shapes)
        ]
    )


def concentration(p):
    ids = (p * (2 ** torch.arange(6))[:, None, None]).sum(0)
    return float((ids.flatten().bincount().float() / ids.numel()).square().sum())


def run(seed, kind):
    torch.manual_seed(seed)
    b = rand(6, 24, 24) / 24**0.5
    w = rand(1, 24) + rand(6, 2) @ rand(2, 24) * 0.7
    other = rand(6, 24)
    w = (w if kind == "aligned" else other) / 24**0.5
    x, q = rand(128, 16, 24), rand(256, 16, 24)
    _, _, h, s = runnet(x, b, w)
    target, paths, _, _ = runnet(q, b, w)
    for m in ["tied", "rank2", "mirror", "rank3", "untied", "half"]:
        p = init(m)
        opt = torch.optim.Adam([t.requires_grad_() for t in p], lr=0.04)
        for _ in range(300):
            opt.zero_grad()
            loss = (torch.einsum("lbtd,ld->lbt", h, weight(p)) - s).square().mean()
            loss.backward()
            opt.step()
        raw = pack(m, b, p)
        bank = load(raw)
        torch.testing.assert_close(
            bank[1], weight(p).half().float() if m == "half" else weight(p)
        )
        pred, r, _, _ = runnet(q, *bank)
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            runnet(q, *bank)
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((pred - target).square().mean() / (target - q).square().mean()),
            path=float((r == paths).all(0).float().mean()),
            agree=float((r == paths).float().mean()),
            hhi=concentration(r),
            teacher=concentration(paths),
            model=len(raw),
            router=len(raw) - 128 - 4 * b.numel(),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(ts),
            mac=6 * (16 * 24 + 8 * 24 * 24),
            load_mac=144 * p[0].shape[1] if len(p) > 1 else 0,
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
