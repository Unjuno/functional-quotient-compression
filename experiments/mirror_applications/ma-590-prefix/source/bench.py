import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=2, vocab_size=25, n_layer=2, n_head=2, n_embd=24, bias=False, dropout=0.0
)


rand = torch.randn


def init(m):
    return dict(
        shared=[rand(1, 96) * 0.1],
        private=[rand(8, 96) * 0.1],
        linear=[rand(8, 4) * 0.3, rand(4, 96) * 0.2],
        mlp=[rand(8, 4) * 0.3, rand(4, 4) * 0.5, rand(4, 96) * 0.2],
        mirror=[
            rand(8, 8) * 0.4,
            rand(2, 8) * 0.6,
            rand(2, 8) * 0.6,
            rand(8, 24) * 0.4,
        ],
        oracle=[],
    )[m]


def generate(net, m, p):
    if m == "oracle":
        t = net.transformer
        h = t.wte(torch.arange(16, 24))[:, None] + t.wpe(torch.tensor([0]))
        out = []
        for l in t.h:
            out.append(l.attn.c_attn(l.ln_1(h))[:, 0, 24:].reshape(8, 2, 24))
            h = l(h)
        return torch.stack(out, 1)
    if m == "mirror":
        a, b, c, d = p
        return (a[:, None, None, :] * b[None, :, None, :] * c[None, None, :, :]) @ d
    if m == "linear":
        v = p[0] @ p[1]
    elif m == "mlp":
        v = (p[0] @ p[1]).tanh() @ p[2]
    else:
        v = p[0].expand(8, -1)
    return v.reshape(8, 2, 2, 24)


def predict(net, x, o, v):
    t = net.transformer
    h = t.wte(x) + t.wpe(torch.ones_like(x))
    for j, l in enumerate(t.h):
        q, k, b = l.attn.c_attn(l.ln_1(h)).chunk(3, -1)

        def kv(u, i):
            return torch.stack([v[o, j, i], u], 1).reshape(-1, 2, 2, 12).transpose(1, 2)

        z = torch.nn.functional.scaled_dot_product_attention(
            q.reshape(-1, 2, 1, 12), kv(k, 0), kv(b, 1)
        )
        h = h + l.attn.c_proj(z.reshape(-1, 24))
        h = h + l.mlp(l.ln_2(h))
    return net.lm_head(t.ln_f(h))


def pack(net, m, p):
    b = b"".join(u.detach().numpy().tobytes() for u in net.parameters())
    return (
        json.dumps([m, len(b), 25, 2, 2, 24, 8, [list(u.shape) for u in p]])
        .encode()
        .ljust(128)
        + b
        + b"".join(u.detach().numpy().tobytes() for u in p)
    )


def load(b):
    m, n, *_, s = json.loads(b[:128])
    net = GPT(GPTConfig(**cfg)).eval().requires_grad_(False)
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(b, "f", n // 4, 128)), net.parameters()
    )
    z = torch.tensor(np.frombuffer(b, "f", offset=128 + n))
    return (
        net,
        m,
        [u.reshape(t) for u, t in zip(z.split([int(np.prod(t)) for t in s]), s)],
    )


def timed(f):
    f()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        f()
        ts.append(time.perf_counter() - start)
    return statistics.median(ts)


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
    if kind == "stress":
        task = rand(8, 16).argsort(1)
    a, q = torch.cartesian_prod(torch.arange(8), torch.arange(12)).T
    o, x = torch.cartesian_prod(torch.arange(8), torch.arange(12, 16)).T
    for m in ["shared", "private", "linear", "mlp", "mirror", "oracle"]:
        torch.manual_seed(seed + 3)
        p = init(m)
        if p:
            opt = torch.optim.Adam([u.requires_grad_() for u in p], lr=0.03)
            for _ in range(250):
                opt.zero_grad()
                loss = ce(predict(net, q, a, generate(net, m, p)), task[a, q])
                loss.backward()
                opt.step()
        raw = pack(net, m, p)
        bank = load(raw)
        v = generate(*bank)
        z = predict(bank[0], x, o, v)
        torch.testing.assert_close(z, predict(net, x, o, generate(net, m, p)))
        if m == "oracle":
            torch.testing.assert_close(
                z, net(torch.stack([16 + o, x], 1))[0][:, 0], atol=1e-4, rtol=1e-4
            )
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float((z.argmax(1) == task[o, x]).float().mean()),
            error=float(ce(z, task[o, x])),
            model=len(raw),
            code=len(raw) - 128 - json.loads(raw[:128])[1],
            sha=hashlib.sha256(raw).hexdigest(),
            gen_s=timed(lambda: generate(*bank)),
            eval_s=timed(lambda: predict(bank[0], x, o, v)),
            gen_mac=dict(
                linear=3072,
                mlp=3200,
                mirror=6144,
                oracle=8 * 2 * (12 * 576 + 48 + 3 * 576),
            ).get(m, 0),
            decode_mac=2 * (12 * 576 + 96) + 600,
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
