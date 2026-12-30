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


def logits(w, x):
    a, b, c, d = w.split([512, 32, 192, 6], 1)
    h = torch.tanh(x @ a.reshape(-1, 32, 16).mT + b[:, None])
    return h @ c.reshape(-1, 6, 32).mT + d[:, None]


def nll(p, y):
    return float(torch.nn.functional.nll_loss(p.mean(0).clamp_min(1e-10).log(), y))


def ece(p, y):
    conf, j = p.mean(0).max(1)
    bins = (conf * 10).long().clamp_max(9)
    return float(
        torch.zeros(10).scatter_add_(0, bins, conf - (j == y).float()).abs().sum()
        / len(y)
    )


def expand(p, m):
    if m in ("snapshot", "packed"):
        return p[0]
    if m == "batch":
        a, b, c, d = p[0].split([512, 32, 192, 6], 1)
        r, s, t, u = p[1].split([16, 32, 32, 6], 1)

        def scale(w, i, j):
            return (
                w.view(1, j.size(1), i.size(1)) * i[:, None] * j[:, :, None]
            ).flatten(1)

        return torch.cat(
            [scale(a, r, s), b.expand(5, -1), scale(c, t, u), d.expand(5, -1)], 1
        )
    if m == "mirror":
        return p[0] + p[1] @ p[2]
    g = torch.Generator().manual_seed(730)
    z = rand(5, len(p[1]), generator=g) @ p[1]
    if m == "swag":
        z = (z + rand(5, 742, generator=g) * p[2]) / 2**0.5
    return p[0] + z


def grouped(x, y, m, state):
    def initial():
        net = torch.nn.Sequential(
            torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 6)
        )
        return torch.nn.utils.parameters_to_vector(net.parameters()).detach()

    p = (
        [torch.stack([initial() for _ in range(5)])]
        if m == "packed"
        else [initial()[None], rand(5, 86).sign()]
    )
    opt = torch.optim.SGD([u.requires_grad_() for u in p], lr=0.08, momentum=0.9)
    torch.set_rng_state(state)
    for _ in range(16):
        for i, j in enumerate(torch.randperm(2048).split(64)):
            opt.param_groups[0]["lr"] = 0.04 * (1 + np.cos(np.pi * i / 31))
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(
                logits(expand(p, m), x[j]).flatten(0, 1), y[j].repeat(5)
            )
            loss.backward()
            opt.step()
    return [u.detach() for u in p]


def run(seed, kind):
    x, y = data(seed, kind)
    initial = torch.get_rng_state()
    torch.nn.Sequential(
        torch.nn.Linear(16, 32), torch.nn.Tanh(), torch.nn.Linear(32, 6)
    )
    state = torch.get_rng_state()
    torch.set_rng_state(initial)
    start = time.perf_counter()
    w = train(x, y)
    common = time.perf_counter() - start
    u = w.mean(0, True)
    _, s, b = torch.linalg.svd(w - u, full_matrices=False)
    for m in ["snapshot", "mirror", "packed", "batch", "swag", "subspace"]:
        train_s = common
        if m in ("packed", "batch"):
            torch.set_rng_state(initial)
            start = time.perf_counter()
            p = grouped(x, y, m, state)
            train_s = time.perf_counter() - start
        elif m == "snapshot":
            p = [w[-5:]]
        elif m == "mirror":
            p = [u, (w[-5:] - u) @ b[:4].T, b[:4]]
        elif m == "swag":
            p = [u, b[:3] * s[:3, None] / 15**0.5, w.std(0)]
        else:
            p = [u, b[:4] * s[:4, None] / 15**0.5]
        v = logits(expand(p, m), x[2048:3072])
        t = (
            min(
                range(7, 16),
                key=lambda i: nll((v / (i / 10)).softmax(-1), y[2048:3072]),
            )
            / 10
        )
        raw = pack(torch.tensor([t]), *p)
        assert len(raw) <= 16000
        temp, *params = load(raw)
        pred, e = timed(
            lambda: (logits(expand(params, m), x[-1024:]) / temp).softmax(-1)
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=nll(pred, y[-1024:]),
            ece=ece(pred, y[-1024:]),
            temperature=t,
            model=len(raw),
            mac=3520,
            sha=hashlib.sha256(raw).hexdigest(),
            train_s=train_s,
            eval_s=e,
            throughput=1024 / e,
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
