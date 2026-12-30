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


def fit(net, h, a, c, n, mask=1):
    c = c.clone().requires_grad_()
    opt = torch.optim.Adam([c], lr=0.03)
    for _ in range(n):
        opt.zero_grad()
        l = task_loss(logits(net, h, (c * mask) @ a))
        l.backward()
        opt.step()
    return c.detach()


def cluster(x, k):
    c = x[:1]

    def dist():
        return ((x[:, None] - c) ** 2).sum(2)

    for _ in range(k - 1):
        i = dist().min(1).argmax()
        c = np.vstack([c, x[i]])
    for _ in range(20):
        i = dist().argmin(1)
        c = np.stack([x[i == j].mean(0) if (i == j).any() else c[j] for j in range(k)])
    return c, i.astype("u1")


def pack(m, a, c):
    fold = m.startswith("fold")
    n = dict(mirror=4, scalar8=8, scalar2=2, fold8=8, vq=3).get(m, 0)
    b = json.dumps([m, n, 16, 24, 8, 4]).encode().ljust(128)
    if fold:
        x = (c @ a).numpy()
    else:
        idx = c.abs().topk(4).indices
        b += a.numpy().tobytes() + idx.numpy().astype("u1").tobytes()
        x = c.gather(1, idx).numpy()
    if not n:
        return b + x.tobytes()
    if m == "vq":
        params, i = cluster(x.reshape(-1, 2), 8)
    else:
        lo, hi = params = np.array([x.min(), x.max()])
        i = np.rint((x - lo) / max(hi - lo, 1e-12) * ((1 << n) - 1))
    return (
        b
        + params.tobytes()
        + np.packbits((i.astype(int)[..., None] >> np.arange(n)) & 1).tobytes()
    )


def load(b):
    m, n, t, d, k, s = json.loads(b[:128])
    b = b[128:]
    if not m.startswith("fold"):
        a = torch.tensor(np.frombuffer(b, "f", k * d)).reshape(k, d)
        idx = torch.tensor(
            np.frombuffer(b, "u1", t * s, k * d * 4), dtype=torch.long
        ).reshape(t, s)
        b = b[k * d * 4 + t * s :]
    if n:
        count = 16 if m == "vq" else 2
        p = np.frombuffer(b, "f", count)
        i = np.unpackbits(np.frombuffer(b, "u1", offset=count * 4)).reshape(-1, n) @ (
            1 << np.arange(n)
        )
        x = (
            p.reshape(-1, 2)[i]
            if m == "vq"
            else p[0] + i * (p[1] - p[0]) / ((1 << n) - 1)
        )
    else:
        x = np.frombuffer(b, "f")
    v = torch.tensor(x, dtype=torch.float32).reshape(t, -1)
    return v if m.startswith("fold") else torch.zeros(t, k).scatter_(1, idx, v) @ a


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
    a, _ = sae(h, 8)
    h = hidden(net, torch.randint(16, (128, 8)))
    q = torch.randint(16, (256, 8)) if kind == "aligned" else x.repeat(16, 1)
    f = io.BytesIO()
    torch.save((cfg, net.state_dict()), f)
    base = f.getvalue()
    config, state = torch.load(io.BytesIO(base), weights_only=True)
    model = GPT(GPTConfig(**config))
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    c = fit(net, h, a, torch.zeros(16, 8), 60)
    mask = torch.zeros_like(c).scatter_(1, c.abs().topk(4).indices, 1)
    c = fit(net, h, a, c, 40, mask) * mask
    for m in ["full", "scalar8", "mirror", "scalar2", "vq", "folded", "fold8"]:
        b = pack(m, a, c)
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
            atoms=0 if m.startswith("fold") else len(a),
            extra_mac=0 if m.startswith("fold") else 384 * len(a),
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
