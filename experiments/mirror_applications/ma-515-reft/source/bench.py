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


def pack(m, z):
    h = json.dumps([m, 64, 16]).encode().ljust(128)
    if m == "full":
        return h + z.astype("<f4").tobytes()
    if m.startswith("scalar"):
        n = int(m[-1])
        a = z.min()
        s = (z.max() - a) / (2**n - 1)
        i = np.rint((z - a) / s).clip(0, 2**n - 1).astype(int)
        return (
            h
            + np.array([a, s], "<f4").tobytes()
            + np.packbits((i[..., None] >> np.arange(n)) & 1).tobytes()
        )
    groups = 4 if m == "mirror" else 1
    parts = (
        [cluster(y, 16) for y in np.split(z, groups, 1)]
        if m != "sharedvq"
        else [cluster(z.reshape(-1, 4), 16)]
    )
    c = np.stack([a for a, i in parts])
    i = np.stack([i for a, i in parts]).ravel()
    return h + c.astype("<f4").tobytes() + (16 * i[::2] + i[1::2]).tobytes()


def load(b):
    m, t, k = json.loads(b[:128])
    if m == "full":
        z = np.frombuffer(b, "<f4", offset=128)
    elif m.startswith("scalar"):
        n = int(m[-1])
        a, s = np.frombuffer(b, "<f4", 2, 128)
        z = a + s * (
            np.unpackbits(np.frombuffer(b, "u1", offset=136)).reshape(-1, n)
            @ (1 << np.arange(n))
        )
    else:
        d = 16 if m == "flat" else 4
        g = 4 if m == "mirror" else 1
        c = np.frombuffer(b, "<f4", g * 16 * d, 128).reshape(g, 16, d)
        raw = np.frombuffer(b, "u1", offset=128 + c.nbytes)
        i = np.stack([raw // 16, raw % 16], 1).reshape(g, -1)
        z = np.column_stack([a[j] for a, j in zip(c, i)])
    return torch.tensor(z.reshape(t, k), dtype=torch.float32)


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
            torch.randperm(16) if kind == "stress" else (torch.arange(16) * a + j) % 16
            for a in [1, 3, 5, 7]
            for j in range(16)
        ]
    )
    train = torch.randint(16, (64, 8))
    q = torch.randint(16, (128, 8))
    u, v, z = fit(
        net,
        (hidden(net, train), rules[:, train[:, -1]]),
        [torch.randn(n, 16) * 0.1 for n in (24, 24, 64)],
        160,
    )
    f = io.BytesIO()
    torch.save((cfg, net.state_dict(), u, v), f)
    base = f.getvalue()
    config, state, u, v = torch.load(io.BytesIO(base), weights_only=True)
    model = GPT(GPTConfig(**config))
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    target = rules[:, q[:, -1]].flatten()
    for m in ["full", "scalar8", "scalar4", "scalar2", "flat", "mirror", "sharedvq"]:
        start = time.perf_counter()
        b = pack(m, z.numpy())
        quant = time.perf_counter() - start

        def predict():
            return pred(model, hidden(model, q), [u, v, load(b)]).flatten(0, 1)

        logits = predict()
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            predict()
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(ce(logits, target)),
            acc=float((logits.argmax(1) == target).float().mean()),
            delta=float((z - load(b)).square().mean()),
            model=len(base) + len(b),
            code=len(b),
            sha=hashlib.sha256(b + base).hexdigest(),
            eval_s=statistics.median(ts),
            quant_s=quant,
            extra_mac=128 * 24 * 16 * 65,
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
