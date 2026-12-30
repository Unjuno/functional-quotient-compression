import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=2, vocab_size=25, n_layer=2, n_head=2, n_embd=24, bias=False, dropout=0.0
)


def init(m):
    z = torch.zeros
    return dict(
        off=[],
        cue=[z(8, 24)],
        full=[z(8, 192)],
        mirror=[z(8, 2), torch.randn(2, 192) * 0.1],
        shift=[z(8, 96)],
        adapter=[torch.randn(8, 24) * 0.1, z(8, 24)],
    )[m]


def forward(net, x, c, o, m, p):
    t = net.transformer
    h = t.wte(torch.stack([c, x], 1)) + t.wpe(torch.arange(2))
    if m == "cue":
        h[:, 0] += p[0][o]
    if m == "mirror":
        v = p[0][o] @ p[1]
    elif m in ["full", "shift"]:
        v = p[0][o]

    def mod(z, j):
        if m == "shift":
            return z + v.reshape(-1, 4, 24)[:, j, None]
        if m in ["full", "mirror"]:
            g, b = v.reshape(-1, 4, 2, 24)[:, j].unbind(1)
            return z * (1 + g[:, None]) + b[:, None]
        return z

    for j, l in enumerate(t.h):
        h = h + l.attn(mod(l.ln_1(h), 2 * j))
        if m == "adapter" and j == 0:
            h = h + (h * p[0][o, None]).sum(-1, keepdim=True) * p[1][o, None]
        h = h + l.mlp(mod(l.ln_2(h), 2 * j + 1))
    return net.lm_head(t.ln_f(h[:, 1]))


def pack(net, m, p):
    b = b"".join(u.detach().numpy().tobytes() for u in net.parameters())
    return (
        json.dumps([m, len(b), 25, 2, 2, 24, 8, [list(x.shape) for x in p]])
        .encode()
        .ljust(128)
        + b
        + b"".join(u.detach().numpy().tobytes() for u in p)
    )


def load(b):
    m, n, *_, shapes = json.loads(b[:128])
    net = GPT(GPTConfig(**cfg)).eval().requires_grad_(False)
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(b, "f", n // 4, 128)), net.parameters()
    )
    z = torch.tensor(np.frombuffer(b, "f", offset=128 + n))
    return (
        net,
        m,
        [
            u.reshape(s)
            for u, s in zip(z.split([int(np.prod(s)) for s in shapes]), shapes)
        ],
    )


def run(seed, kind):
    torch.manual_seed(seed)
    task = torch.rand(8, 16).argsort(1)
    net = GPT(GPTConfig(**cfg))
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    o, x = torch.cartesian_prod(torch.arange(8), torch.arange(16)).T
    for _ in range(500):
        opt.zero_grad()
        loss = ce(net(torch.stack([16 + o, x], 1))[0][:, 0], task[o, x])
        loss.backward()
        opt.step()
    net.eval().requires_grad_(False)
    a, q = torch.cartesian_prod(torch.arange(8), torch.arange(12)).T
    o, x = torch.cartesian_prod(torch.arange(8), torch.arange(12, 16)).T
    c = torch.full_like(x, 24) if kind == "aligned" else 16 + (o + 1) % 8
    for m in ["off", "cue", "full", "mirror", "shift", "adapter"]:
        p = init(m)
        if p:
            opt = torch.optim.Adam([u.requires_grad_() for u in p], lr=0.03)
            for _ in range(200):
                opt.zero_grad()
                loss = ce(forward(net, q, torch.full_like(q, 24), a, m, p), task[a, q])
                loss.backward()
                opt.step()
        raw = pack(net, m, p)
        model, mode, pars = load(raw)

        def predict():
            return forward(model, x, c, o, mode, pars)

        z = predict()
        torch.testing.assert_close(z, forward(net, x, c, o, m, p))
        assert torch.isfinite(z).all()
        times = []
        for _ in range(7):
            start = time.perf_counter()
            predict()
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float((z.argmax(1) == task[o, x]).float().mean()),
            error=float(ce(z, task[o, x])),
            peak=float(z.abs().max()),
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            mac=28632 + 384 * (m == "mirror") + 48 * (m == "adapter"),
            extra_mult=192 * (m in ["mirror", "full"]) + 48 * (m == "adapter"),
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
