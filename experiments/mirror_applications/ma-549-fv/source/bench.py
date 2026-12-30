import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=2, vocab_size=25, n_layer=2, n_head=2, n_embd=24, bias=False, dropout=0.0
)


def forward(net, x, c, v, s):
    t = net.transformer
    h = t.wte(torch.stack([c, x], 1)) + t.wpe(torch.arange(2))
    for j, block in enumerate(t.h):
        mask = s[:, None] == 2 * j + torch.arange(2)
        h = block(h + mask[:, :, None] * v[:, None])
    return net.lm_head(t.ln_f(h[:, 1]))


def books():
    def bits(x, n):
        return (x[:, None] >> torch.arange(n)) & 1

    b = bits(torch.arange(8), 3)
    return dict(
        binary=b,
        repeat=b[:, [0, 1, 2, 0, 1, 2, 0]],
        random=bits(torch.randperm(128)[:8], 7),
        onehot=torch.eye(8, dtype=torch.long),
        mirror=(b @ b[1:].T) % 2,
        triple=b.repeat(1, 3),
    )


def decode(b, q):
    return (q[:, None] != b).sum(2).argmin(1)


def pack(net, v, b):
    base = b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    return (
        json.dumps([len(base), 25, 2, 2, 24, 8, b.shape[1], 0]).encode().ljust(128)
        + base
        + v.numpy().tobytes()
        + np.packbits(b.numpy()).tobytes()
    )


def load(raw):
    n, *_ = json.loads(raw[:128])
    net = GPT(GPTConfig(**cfg)).eval().requires_grad_(False)
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(raw, "f", n // 4, 128)), net.parameters()
    )
    v = torch.tensor(np.frombuffer(raw, "f", 192, 128 + n)).reshape(8, 24)
    b = (
        torch.tensor(np.unpackbits(np.frombuffer(raw, "u1", offset=128 + n + 768)))
        .long()
        .reshape(8, -1)
    )
    return net, v, b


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
    v = torch.zeros(8, 24, requires_grad=True)
    opt = torch.optim.Adam([v], lr=0.05)
    o, x = torch.cartesian_prod(torch.arange(8), torch.arange(8)).T
    for _ in range(150):
        opt.zero_grad()
        loss = ce(
            forward(net, x, torch.full_like(x, 24), v[o], torch.zeros_like(o)),
            task[o, x],
        )
        loss.backward()
        opt.step()
    o, x = torch.cartesian_prod(torch.arange(8), torch.arange(8, 16)).repeat(32, 1).T
    flip = torch.rand(len(x), 9) < 0.1
    bad = (o + torch.randint(1, 8, o.shape) * (torch.rand(len(x)) < 0.25)) % 8
    for m, book in books().items():
        raw = pack(net, v.detach(), book)
        model, bank, b = load(raw)
        assert torch.equal(book, b) and torch.equal(bank, v)
        width = b.shape[1]
        q = b[o] ^ flip[:, :width] if kind == "aligned" else b[bad]

        def predict(query):
            j = decode(b, query)
            return j, forward(
                model, x, torch.full_like(x, 24), bank[j], torch.zeros_like(o)
            )

        clean = predict(b[o])[1]
        j, z = predict(q)
        times = []
        for _ in range(7):
            start = time.perf_counter()
            predict(q)
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float((z.argmax(1) == task[o, x]).float().mean()),
            clean=float((clean.argmax(1) == task[o, x]).float().mean()),
            route=float((o == j).float().mean()),
            distance=int(torch.pdist(b.float(), p=0).min()),
            bits=width,
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            mac=28632,
            bit_comparisons=8 * width,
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
