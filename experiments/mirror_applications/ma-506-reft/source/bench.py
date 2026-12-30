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


def view(m, h, b, c):
    if m == "base":
        return h
    a = torch.matrix_exp(c - c.T) - torch.eye(8) if m == "mirror" else c
    return h + h @ b @ a @ b.T


def logits(net, m, h, b, c):
    return net.lm_head(net.transformer.ln_f(view(m, h, b, c)))


def bank(net, m, x, bs, cs):
    h = hidden(net, x)
    return torch.stack(
        [logits(net, m, h, bs[j if m == "private" else -1], cs[j]) for j in range(4)]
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
    h = hidden(net, x)
    init = torch.linalg.qr(torch.randn(24, 8))[0]
    targets = [
        (x[:, -1] + j) % 16 if kind == "aligned" else torch.randperm(16)[x[:, -1]]
        for j in range(2, 6)
    ]
    for m in ["base", "random", "free", "mirror", "private"]:
        start = time.perf_counter()
        bs = []
        cs = []
        before = []
        for j, y in enumerate(targets):
            raw = (
                (init if not j or m == "private" else raw.detach())
                .clone()
                .requires_grad_(m not in ["base", "random"])
            )
            c = torch.zeros(8, 8, requires_grad=True)
            opt = torch.optim.Adam([raw, c], lr=0.03)
            if m != "base":
                for _ in range(80):
                    b = torch.linalg.qr(raw)[0] if raw.requires_grad else init
                    opt.zero_grad()
                    loss = ce(logits(net, m, h, b, c), y)
                    loss.backward()
                    opt.step()
            # Keep the same parameterization between tasks to avoid QR sign changes.
            b = torch.linalg.qr(raw.detach())[0] if raw.requires_grad else init
            bs.append(b)
            cs.append(c.detach())
            before.append(float(ce(logits(net, m, h, b, c.detach()), y)))
        fit = time.perf_counter() - start
        f = io.BytesIO()
        torch.save(
            (
                cfg,
                net.state_dict(),
                m,
                torch.stack(bs if m == "private" else bs[-1:]) if m != "base" else None,
                torch.stack(cs) if m != "base" else None,
            ),
            f,
        )
        buf = f.getvalue()
        config, state, mode, bases, codes = torch.load(
            io.BytesIO(buf), weights_only=True
        )
        model = GPT(GPTConfig(**config))
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        if mode == "base":
            bases = codes = [None] * 4
        pred = bank(model, mode, x, bases, codes)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            bank(model, mode, x, bases, codes)
            ts.append(time.perf_counter() - t)
        final = [float(ce(z, y)) for z, y in zip(pred, targets)]
        overlap = (
            np.mean([float((b.T @ bs[-1]).square().sum() / 8) for b in bs[:-1]])
            if m != "base"
            else None
        )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=np.mean(final),
            initial=np.mean(before),
            drift=np.mean(np.subtract(final, before)[:-1]),
            overlap=overlap,
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            extra_mac=0 if m == "base" else 64 * (24 * 16 + 64),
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
