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
    c = rand(8, 4) * 0.2
    b = rand(4, 24) * 0.1
    a, d = rand(24, 4) * 0.1, torch.zeros(4, 24)
    return dict(
        prompt=[c, b],
        adapter=[c, a, d],
        separate=[c, b, a, d, c.clone()],
        mirror=[c, b, a, d],
        private=[torch.zeros(8, 24), a, d, c],
    )[m]


def predict(net, x, o, cue, m, p):
    t = net.transformer
    if m == "adapter":
        v = 0
    elif m == "private":
        v = p[0][o]
    else:
        v = p[0][o] @ p[1]
    h = torch.stack([t.wte(cue) + v, t.wte(x)], 1) + t.wpe(torch.arange(2))
    h = t.h[0](h)
    if m != "prompt":
        a, d = p[1:3] if m in ("private", "adapter") else p[2:4]
        z = p[-1] if m in ("private", "separate") else p[0]
        j = (o + 1) % 8 if m == "shuffle" else o
        h = h + ((h @ a) * z[j, None]) @ d
    return net.lm_head(t.ln_f(t.h[1](h)[:, 1]))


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
    a, q = torch.cartesian_prod(torch.arange(8), torch.arange(12)).T
    o, x = torch.cartesian_prod(torch.arange(8), torch.arange(12, 16)).T
    cue = torch.full_like(o, 24) if kind == "aligned" else 16 + (o + 1) % 8
    for m in ["prompt", "adapter", "separate", "private", "mirror", "shuffle"]:
        if m != "shuffle":
            torch.manual_seed(seed + 7)
            p = init(m)
            opt = torch.optim.Adam([u.requires_grad_() for u in p], lr=0.03)
            for _ in range(200):
                opt.zero_grad()
                loss = ce(predict(net, q, a, torch.full_like(a, 24), m, p), task[a, q])
                loss.backward()
                opt.step()
        raw = pack(net, m, p)
        model, mode, params = load(raw)

        def f():
            return predict(model, x, o, cue, mode, params)

        z = f()
        torch.testing.assert_close(z, predict(net, x, o, cue, m, p))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float((z.argmax(1) == task[o, x]).float().mean()),
            error=float(ce(z, task[o, x])),
            model=len(raw),
            code=len(raw) - 128 - json.loads(raw[:128])[1],
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=timed(f),
            mac=28632 + 96 * (m not in ("private", "adapter")) + 384 * (m != "prompt"),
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
