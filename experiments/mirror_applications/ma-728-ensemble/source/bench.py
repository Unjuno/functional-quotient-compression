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


def data(seed, kind):
    torch.manual_seed(seed)
    x = rand(4096, 16)
    if kind == "stress":
        x[-1024:] *= 2
    logits = torch.tanh(x @ rand(16, 32) / 4) @ rand(32, 6) / 2
    y = torch.multinomial(logits.softmax(-1), 1).flatten()
    return x, y


def train(x, y):
    model = torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 6)
    )
    opt = torch.optim.SGD(model.parameters(), lr=0.08, momentum=0.9)
    bank = []
    for _ in range(16):
        for i, j in enumerate(torch.randperm(2048).split(64)):
            opt.param_groups[0]["lr"] = 0.04 * (1 + np.cos(np.pi * i / 31))
            opt.zero_grad()
            torch.nn.functional.cross_entropy(model(x[j]), y[j]).backward()
            opt.step()
        bank.append(torch.nn.utils.parameters_to_vector(model.parameters()).detach())
    return torch.stack(bank)


def predict(w, x):
    a, b, c, d = w.split([512, 32, 192, 6], 1)
    h = torch.tanh(x @ a.reshape(-1, 32, 16).mT + b[:, None])
    return (h @ c.reshape(-1, 6, 32).mT + d[:, None]).softmax(-1)


def encode(w, m):
    u = w.mean(0, True)
    if m == "full":
        return pack(w)
    if m == "last":
        return pack(w[-1:])
    if m == "swa":
        return pack(u)
    if m == "swag":
        return pack(u, w.std(0), w - u)
    b = torch.linalg.svd(w - u, full_matrices=False).Vh[: 2 if m == "half" else 4]
    return pack(u, (w - u) @ b.T, b)


def decode(p, m):
    if len(p) == 1:
        return p[0]
    u, z, b = p
    if m != "swag":
        return u + z @ b
    g = torch.Generator().manual_seed(727)
    return (
        u
        + (rand(16, 742, generator=g) * z + rand(16, 16, generator=g) @ b / 15**0.5)
        / 2**0.5
    )


def nll(p, y):
    return float(torch.nn.functional.nll_loss(p.mean(0).clamp_min(1e-10).log(), y))


def select(p):
    d = torch.cdist(p.flatten(1), p.flatten(1)).square()
    best = torch.full((len(p),), float("inf"))
    ids = []
    for _ in range(4):
        cost = torch.minimum(best, d).sum(1)
        cost[ids] = float("inf")
        j = int(cost.argmin())
        ids.append(j)
        best = torch.minimum(best, d[j])
    return ids


def ece(p, y):
    conf, j = p.mean(0).max(1)
    bins = (conf * 10).long().clamp_max(9)
    return float(
        torch.zeros(10).scatter_add_(0, bins, conf - (j == y).float()).abs().sum()
        / len(y)
    )


def run(seed, kind):
    x, y = data(seed, kind)
    w = train(x, y)
    u, z, b = load(encode(w, "mirror"))
    val = predict(u + z @ b, x[2048:3072])
    ids = select(val)
    best = (
        (-val[:, torch.arange(1024), y[2048:3072]].log().mean(1))
        .topk(4, largest=False)
        .indices
    )
    for m in ["full", "mirror", "best", "random", "raw", "swa"]:
        j = dict(
            full=list(range(16)),
            mirror=ids,
            best=best.tolist(),
            random=torch.randperm(16, generator=torch.Generator().manual_seed(728))[
                :4
            ].tolist(),
            raw=ids,
            swa=[],
        )[m]
        raw = pack(u) if m == "swa" else pack(w[j]) if m == "raw" else pack(u, z[j], b)
        p = load(raw)
        pred, e = timed(lambda: predict(decode(p, m), x[-1024:]))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=nll(pred, y[-1024:]),
            ece=ece(pred, y[-1024:]),
            ids=j,
            div=float(pred.var(0, unbiased=False).mean()),
            model=len(raw),
            mac=704 * len(pred),
            sha=hashlib.sha256(raw).hexdigest(),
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
