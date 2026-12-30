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


def rotate(x, c):
    for j in range(3):
        y = x.reshape(4, len(x[0]), -1, 2, 2**j)
        a, b = y.unbind(3)
        theta = c[:, j].reshape(4, 1, -1, 2**j)
        u, v = theta.cos(), theta.sin()
        x = torch.stack([a * u - b * v, b * u + a * v], 3).reshape_as(x)
    return x


def view(m, h, b, c):
    if m == "boft":
        return rotate(h.expand(4, -1, -1), c)
    z = h @ b
    if m == "loreft":
        return h + (h @ c - z) @ b.T
    if m == "dense":
        return h + (z @ torch.matrix_exp(c - c.transpose(1, 2)) - z) @ b.T
    return h + (rotate(z.expand(4, -1, -1), c) - z) @ b.T


def head(net, h):
    return net.lm_head(net.transformer.ln_f(h))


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
    h = hidden(net, x)
    init = torch.linalg.qr(torch.randn(24, 8))[0]
    targets = [
        (x[:, -1] + j) % 16 if kind == "aligned" else torch.randperm(16)[x[:, -1]]
        for j in range(2, 6)
    ]
    labels = torch.stack(targets).flatten()
    for m, shape in [
        ("loreft", (4, 24, 8)),
        ("boft", (4, 3, 12)),
        ("dense", (4, 8, 8)),
        ("mirror", (4, 3, 4)),
    ]:
        t = time.perf_counter()
        raw = init.clone().requires_grad_()
        c = (
            init.repeat(4, 1, 1) if m == "loreft" else torch.zeros(shape)
        ).requires_grad_()
        opt = torch.optim.Adam([raw, c], lr=0.03)
        for _ in range(120):
            b = torch.linalg.qr(raw)[0] if m != "boft" else None
            opt.zero_grad()
            loss = ce(head(net, view(m, h, b, c)).flatten(0, 1), labels)
            loss.backward()
            opt.step()
        fit = time.perf_counter() - t
        b = torch.linalg.qr(raw.detach())[0] if m != "boft" else None
        f = io.BytesIO()
        torch.save((cfg, net.state_dict(), m, b, c.detach()), f)
        buf = f.getvalue()
        config, state, m, b, c = torch.load(io.BytesIO(buf), weights_only=True)
        model = GPT(GPTConfig(**config))
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        features = hidden(model, x)
        pred = head(model, view(m, features, b, c)).flatten(0, 1)
        ts = []
        vs = []
        for _ in range(21):
            t = time.perf_counter()
            view(m, features, b, c)
            vs.append(time.perf_counter() - t)
            t = time.perf_counter()
            head(model, view(m, hidden(model, x), b, c))
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(ce(pred, labels)),
            acc=float((pred.argmax(1) == labels).float().mean()),
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            transform_s=statistics.median(vs),
            fit_s=fit,
            angles=c.numel() if m in ["boft", "mirror"] else 0,
            view_mac=dict(mirror=15360, boft=0, dense=19456, loreft=27648)[m],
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
