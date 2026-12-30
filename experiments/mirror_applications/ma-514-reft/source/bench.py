import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=8, vocab_size=16, n_layer=1, n_head=2, n_embd=24, bias=False, dropout=0.0
)


def hidden(net, x):
    t = net.transformer
    return t.h[0](t.wte(x) + t.wpe(torch.arange(8)))[:, -1]


def subset(p, i):
    return [a[:, i].clone().contiguous() for a in p]


def pred(net, h, p):
    u, v, z = p
    return net.lm_head(net.transformer.ln_f(h + (h @ u * z[:, None]) @ v.T))


def loss(net, data, p):
    h, y = data
    return ce(pred(net, h, p).flatten(0, 1), y.flatten())


def fit(net, data, p, n):
    p = [a.clone().requires_grad_() for a in p]
    opt = torch.optim.Adam(p, lr=0.03)
    for _ in range(n):
        opt.zero_grad()
        l = loss(net, data, p)
        l.backward()
        opt.step()
    return [a.detach() for a in p]


def select(net, data, p):
    idx = torch.arange(p[0].shape[1])
    return (
        torch.stack([loss(net, data, subset(p, idx[idx != i])) for i in idx])
        .topk(6)
        .indices
    )


def run(seed, kind):
    torch.manual_seed(seed)
    net = GPT(GPTConfig(**cfg))
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    x = (torch.arange(16)[:, None] + torch.arange(8)) % 16
    for _ in range(200):
        a = x[torch.randint(16, (32,))]
        opt.zero_grad()
        loss = net(a, (a + 1) % 16)[1]
        loss.backward()
        opt.step()
    net.eval().requires_grad_(False)
    rules = torch.stack(
        [
            torch.randperm(16) if kind == "stress" else (torch.arange(16) + j) % 16
            for j in range(2, 10)
        ]
    )

    def sample(n):
        a = torch.randint(16, (n, 8))
        return a, (hidden(net, a), rules[:, a[:, -1]])

    _, train = sample(128)
    _, val = sample(64)
    _, val2 = sample(64)
    q, (_, target) = sample(256)
    init = [torch.randn(n, 24) * 0.1 for n in (24, 24, 8)]
    t = time.perf_counter()
    large = fit(net, train, init, 80)
    pre = time.perf_counter() - t
    t = time.perf_counter()
    small = fit(net, train, subset(init, slice(6)), 80)
    sm = time.perf_counter() - t
    t = time.perf_counter()
    i = select(net, val, large)
    sel = time.perf_counter() - t
    j = select(net, val2, large)
    overlap = len(set(i.tolist()) & set(j.tolist()))
    u, v, z = large
    energy = (
        ((train[0] @ u).square().mean(0) * v.square().sum(0) * z.square().mean(0))
        .topk(6)
        .indices
    )
    for m, ix in [
        ("full", slice(None)),
        ("random", torch.randperm(24)[:6]),
        ("small", slice(None)),
        ("mirror", i),
        ("energy", energy),
    ]:
        t = time.perf_counter()
        p = fit(net, train, subset(small if m == "small" else large, ix), 40)
        elapsed = (
            time.perf_counter()
            - t
            + (sm if m == "small" else pre)
            + (sel if m == "mirror" else 0)
        )
        f = io.BytesIO()
        torch.save((cfg, net.state_dict(), m, p), f)
        buf = f.getvalue()
        config, state, mode, parts = torch.load(io.BytesIO(buf), weights_only=True)
        model = GPT(GPTConfig(**config))
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        logits = pred(model, hidden(model, q), parts)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            pred(model, hidden(model, q), parts)
            ts.append(time.perf_counter() - t)
        k = p[0].shape[1]
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(ce(logits.flatten(0, 1), target.flatten())),
            accuracy=float((logits.argmax(2) == target).float().mean()),
            jaccard=overlap / (12 - overlap) if m == "mirror" else None,
            atoms=k,
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=elapsed,
            extra_mac=256 * 24 * k * 9,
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
