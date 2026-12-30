import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=8, vocab_size=16, n_layer=4, n_head=2, n_embd=24, bias=False, dropout=0.0
)


def forward(net, x, d=None):
    t = net.transformer
    h = t.wte(x) + t.wpe(torch.arange(8))
    states = []
    if d is not None:
        h = h.repeat(len(d), 1, 1)
    for j, block in enumerate(t.h):
        h = block(h)
        if d is not None:
            h[:, -1] += d[:, j].repeat_interleave(len(x), 0)
        states.append(h[:, -1].clone())
    return net.lm_head(t.ln_f(h[:, -1])).log_softmax(1).reshape(
        -1, len(x), 16
    ), torch.stack(states, 1)


def expand(m, z, span):
    if m == "mirror":
        return z[0] + torch.arange(4) / 3 * (z[1] - z[0])
    if m == "interval":
        return z[0] * ((torch.arange(4) >= span[0]) & (torch.arange(4) < span[1]))
    return z.expand(4)


def metrics(x, ref, y):
    pos = x[:, -1][None, :] % 2 == torch.arange(8)[:, None] % 2
    gain = (y - ref).diagonal(dim1=0, dim2=2).T[pos].mean()
    spill = (ref.exp() * (ref - y)).sum(2)[~pos].mean()
    return spill + 0.01 * torch.relu(1.15 - gain) ** 2, gain, spill


def train(m, net, x, d):
    ref = forward(net, x)[0]
    best = float("inf")
    for span in (
        [(i, j) for i in range(4) for j in range(i + 1, 5)] if m == "interval" else [()]
    ):
        z = torch.full((dict(mirror=2, free=4).get(m, 1),), 0.1, requires_grad=True)
        opt = torch.optim.Adam([z], lr=0.02)
        for _ in range(40):
            opt.zero_grad()
            y = forward(net, x, d[:, None] * expand(m, z, span)[None, :, None])[0]
            loss = metrics(x, ref, y)[0]
            loss.backward()
            opt.step()
        with torch.no_grad():
            loss = float(
                metrics(
                    x,
                    ref,
                    forward(net, x, d[:, None] * expand(m, z, span)[None, :, None])[0],
                )[0]
            )
            if loss < best:
                best = loss
                winner = z.detach(), span
    return winner


def pack(m, d, z, span):
    return (
        json.dumps([m, len(z), 8, 24]).encode().ljust(128)
        + d.numpy().astype("<f4").tobytes()
        + z.numpy().astype("<f4").tobytes()
        + bytes(span)
    )


def load(b):
    m, n, _, _ = json.loads(b[:128])
    d = torch.tensor(np.frombuffer(b, "<f4", 192, 128)).reshape(8, 24)
    z = torch.tensor(np.frombuffer(b, "<f4", n, 896))
    return d[:, None] * expand(m, z, b[896 + 4 * n :])[None, :, None]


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
    _, h = forward(net, x)
    labels = (x[:, -1] + 1) % 16
    d = torch.stack([h[labels == i].mean(0) - h[labels != i].mean(0) for i in range(8)])
    d = torch.nn.functional.normalize(d[:, -1], dim=-1)
    cal = torch.randint(16, (32, 8))
    q = torch.randint(16, (128, 8)) if kind == "aligned" else x
    f = io.BytesIO()
    torch.save((cfg, net.state_dict()), f)
    base = f.getvalue()
    config, state = torch.load(io.BytesIO(base), weights_only=True)
    model = GPT(GPTConfig(**config))
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    ref = forward(model, q)[0]
    for m in ["scalar", "interval", "mirror", "free"]:
        t = time.perf_counter()
        z, span = train(m, net, cal, d)
        fit = time.perf_counter() - t
        b = pack(m, d, z, span)
        _, gain, spill = metrics(q, ref, forward(model, q, load(b))[0])
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            forward(model, q, load(b))
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(spill),
            gain=float(gain),
            schedule=expand(m, z, span).tolist(),
            model=len(base) + len(b),
            schedule_bytes=len(b) - 896,
            sha=hashlib.sha256(b + base).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            updates=400 if m == "interval" else 40,
            adds=8 * len(q) * 4 * 24,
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
