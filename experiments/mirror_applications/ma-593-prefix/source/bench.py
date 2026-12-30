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


def predict(net, x, o, v):
    t = net.transformer
    h = torch.stack([t.wte(torch.full_like(x, 24)) + v[o], t.wte(x)], 1) + t.wpe(
        torch.arange(2)
    )
    for l in t.h:
        h = l(h)
    return net.lm_head(t.ln_f(h[:, 1]))


def keys(m, seed):
    gen = torch.Generator().manual_seed(seed)
    sign = torch.randint(2, (8, 24), generator=gen).float() * 2 - 1
    if m == "map":
        return torch.diag_embed(sign)
    if m == "hadamard":
        h = torch.ones(1, 1)
        for _ in range(3):
            h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
        return sign[:, :, None] * torch.block_diag(h, h, h) / 8**0.5
    return sign[:, :, None] * torch.eye(24)[torch.rand(8, 24, generator=gen).argsort(1)]


def pack(net, m, v, n, seed):
    base = b"".join(u.detach().numpy().tobytes() for u in net.parameters())
    n = 1 if m == "one" else n
    raw = (
        json.dumps([m, len(base), n, seed, 24, 2, 2, 25, 8]).encode().ljust(128) + base
    )
    if m == "int8":
        s = v.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
        return (
            raw + s.numpy().tobytes() + (v / s).round().numpy().astype("i1").tobytes()
        )
    if m == "svd":
        a, s, b = torch.linalg.svd(v, full_matrices=False)
        return raw + (a[:, :3] * s[:3]).numpy().tobytes() + b[:3].numpy().tobytes()
    if m != "private":
        v = (v[:, None] @ keys(m, seed)).reshape(-1, n, 24).sum(0)
    return raw + v.numpy().tobytes()


def load(raw):
    m, k, n, seed, *_ = json.loads(raw[:128])
    net = GPT(GPTConfig(**cfg)).eval().requires_grad_(False)
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(raw, "f", k // 4, 128)), net.parameters()
    )
    b = raw[128 + k :]
    if m == "int8":
        s = torch.tensor(np.frombuffer(b, "f", 8))[:, None]
        i = torch.tensor(np.frombuffer(b, "i1", offset=32)).reshape(8, 24)
        return net, lambda: s * i
    z = torch.tensor(np.frombuffer(b, "f")).reshape(-1, 24)
    if m == "private":
        return net, lambda: z
    if m == "svd":
        return net, lambda: z[0].reshape(8, 3) @ z[1:]
    key = keys(m, seed).transpose(1, 2)
    return net, lambda: (z[torch.arange(8) % n, None] @ key).squeeze(1)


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
    a, q = torch.cartesian_prod(torch.arange(8), torch.arange(12)).T
    o, x = torch.cartesian_prod(torch.arange(8), torch.arange(12, 16)).T
    v = torch.zeros(8, 24, requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.03)
    for _ in range(200):
        opt.zero_grad()
        loss = ce(predict(net, q, a, v), task[a, q])
        loss.backward()
        opt.step()
    v = v.detach()
    for m in ["private", "int8", "mirror", "map", "hadamard", "svd", "one"]:
        raw = pack(net, m, v, 4 if kind == "aligned" else 2, seed + 27)
        model, read = load(raw)
        prompt = read()
        z = predict(model, x, o, prompt)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float((z.argmax(1) == task[o, x]).float().mean()),
            error=float(ce(z, task[o, x])),
            nmse=float((prompt - v).square().mean() / v.square().mean()),
            model=len(raw),
            code=len(raw) - 128 - json.loads(raw[:128])[1],
            sha=hashlib.sha256(raw).hexdigest(),
            gen_s=timed(read),
            eval_s=timed(lambda: predict(model, x, o, prompt)),
            gen_mac=dict(private=0, int8=0, svd=576).get(m, 4608),
            decode_mac=28632,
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
