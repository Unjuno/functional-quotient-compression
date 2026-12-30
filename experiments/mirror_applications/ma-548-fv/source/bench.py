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


def pack(net, m, v, s):
    base = b"".join(p.detach().numpy().tobytes() for p in net.parameters())
    b = json.dumps([m, len(base), 25, 2, 2, 24, 8, 3]).encode().ljust(128) + base
    if m == "off":
        return b
    b += np.packbits((s.numpy()[:, None] >> np.arange(2)) & 1).tobytes()
    if m == "mirror":
        u, d, w = torch.linalg.svd(v, full_matrices=False)
        return (
            b
            + (u[:, :3] * d[:3]).half().numpy().tobytes()
            + w[:3].half().numpy().tobytes()
        )
    if m == "int8":
        scale = v.abs().amax(1, keepdim=True).clamp_min(1e-9) / 127
        return (
            b
            + scale.numpy().tobytes()
            + (v / scale).round().numpy().astype("i1").tobytes()
        )
    return b + v.numpy().tobytes()


def load(b):
    m, n, *_ = json.loads(b[:128])
    net = GPT(GPTConfig(**cfg)).eval().requires_grad_(False)
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(b, "f", n // 4, 128)), net.parameters()
    )
    b = b[128 + n :]
    if m == "off":
        return net, torch.zeros(8, 24), torch.zeros(8, dtype=torch.long)
    s = torch.tensor(
        np.unpackbits(np.frombuffer(b, "u1", 2)).reshape(8, 2) @ np.array([1, 2])
    )
    b = b[2:]
    if m == "mirror":
        p = torch.tensor(np.frombuffer(b, "f2")).float()
        v = p[:24].reshape(8, 3) @ p[24:].reshape(3, 24)
    elif m == "int8":
        v = torch.tensor(np.frombuffer(b, "f", 8))[:, None] * torch.tensor(
            np.frombuffer(b, "i1", offset=32)
        ).reshape(8, 24)
    else:
        v = torch.tensor(np.frombuffer(b, "f")).reshape(8, 24)
    return net, v, s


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
    v = torch.zeros(4, 8, 24, requires_grad=True)

    def scores(states):
        s, o, x = torch.cartesian_prod(torch.arange(4), torch.arange(8), states).T
        z = forward(net, x, torch.full_like(x, 24), v[s, o], s)
        return ce(z, task[o, x], reduction="none").reshape(4, 8, -1).mean(-1)

    opt = torch.optim.Adam([v], lr=0.05)
    for _ in range(150):
        opt.zero_grad()
        loss = scores(torch.arange(8)).mean()
        loss.backward()
        opt.step()
    val = scores(torch.arange(8, 12)).detach()
    v = v.detach()
    best = val.argmin(0)
    o, x = torch.cartesian_prod(torch.arange(8), torch.arange(12, 16)).T
    c = torch.full_like(x, 24) if kind == "aligned" else 16 + (o + 1) % 8
    for m, s in [
        ("off", best),
        ("global", val.mean(1).argmin().repeat(8)),
        ("full", best),
        ("mirror", best),
        ("int8", best),
        ("random", torch.randint(4, (8,))),
    ]:
        raw = pack(net, m, v[s, torch.arange(8)], s)
        model, vec, site = load(raw)

        def predict():
            return forward(model, x, c, vec[o], site[o])

        z = predict()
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
            nll=float(ce(z, task[o, x])),
            model=len(raw),
            code=len(raw) - 128 - json.loads(raw[:128])[1],
            sites="".join(map(str, site.tolist())),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            mac=2 * (2 * (4 * 24**2 + 2 * 24 * 96) + 2 * 4 * 24) + 24 * 25,
            load_mac=576 if m == "mirror" else 0,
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
