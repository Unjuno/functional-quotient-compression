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


def sae(h, n):
    enc = torch.nn.Linear(24, n)
    dec = torch.nn.Linear(n, 24, bias=False)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=0.02)
    for _ in range(250):
        opt.zero_grad()
        z = enc(h).relu()
        loss = (dec(z) - h).square().mean() + 0.001 * z.mean()
        loss.backward()
        opt.step()
    return torch.nn.functional.normalize(dec.weight.detach().T, dim=1), (
        enc(h).detach() > 0
    ).float().mean(0)


def logits(net, h, v):
    return net.lm_head(net.transformer.ln_f(h + v[:, None]))


def task_loss(z):
    return ce(z.flatten(0, 1), torch.arange(16).repeat_interleave(z.shape[1]))


def fit(net, h, a, c, n):
    c = c.clone().requires_grad_()
    opt = torch.optim.Adam([c], lr=0.03)
    for _ in range(n):
        opt.zero_grad()
        l = task_loss(logits(net, h, c @ a))
        l.backward()
        opt.step()
    return c.detach()


def pack(m, a, c):
    parts = [c @ a] if m == "folded" else [a, c]
    return json.dumps([m, len(a), 24, 16]).encode().ljust(128) + b"".join(
        v.numpy().astype("<f4").tobytes() for v in parts
    )


def load(b):
    m, n, d, t = json.loads(b[:128])
    p = torch.tensor(np.frombuffer(b, "<f4", offset=128))
    if m == "folded":
        return p.reshape(t, d)
    return p[n * d :].reshape(t, n) @ p[: n * d].reshape(n, d)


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
    train = torch.randint(16, (512, 8))
    h = hidden(net, train)
    a, freq = sae(h, 48)
    small, _ = sae(h, 8)
    h = hidden(net, torch.randint(16, (128, 8)))
    val = hidden(net, torch.randint(16, (128, 8)))
    rand = torch.randperm(48)[:8]
    q = torch.randint(16, (256, 8)) if kind == "aligned" else x.repeat(16, 1)
    f = io.BytesIO()
    torch.save((cfg, net.state_dict()), f)
    base = f.getvalue()
    config, state = torch.load(io.BytesIO(base), weights_only=True)
    model = GPT(GPTConfig(**config))
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    c = fit(net, h, a, torch.zeros(16, 48), 60)
    scores = torch.stack(
        [task_loss(logits(net, val, c @ a - c[:, j, None] * a[j])) for j in range(48)]
    )
    for m, idx in [
        ("full", torch.arange(48)),
        ("frequency", freq.topk(8).indices),
        ("random", rand),
        ("small", None),
        ("mirror", scores.topk(8).indices),
        ("folded", torch.arange(48)),
    ]:
        bank = small if idx is None else a[idx]
        z = fit(net, h, small, torch.zeros(16, 8), 60) if idx is None else c[:, idx]
        z = fit(net, h, bank, z, 40)
        b = pack(m, bank, z)
        pred = logits(model, hidden(model, q), load(b))
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            logits(model, hidden(model, q), load(b))
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(task_loss(pred)),
            acc=float((pred.argmax(2) == torch.arange(16)[:, None]).float().mean()),
            model=len(base) + len(b),
            code=len(b),
            sha=hashlib.sha256(b + base).hexdigest(),
            eval_s=statistics.median(ts),
            atoms=0 if m == "folded" else len(bank),
            extra_mac=0 if m == "folded" else 384 * len(bank),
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
