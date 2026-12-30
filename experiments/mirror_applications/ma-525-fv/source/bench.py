import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=2, vocab_size=48, n_layer=2, n_head=4, n_embd=32, bias=False, dropout=0.0
)


def predict(net, q, ids, v):
    t = net.transformer
    h = torch.stack([v[ids], t.wte(q)], 1) + t.wpe(torch.arange(2))
    for block in t.h:
        h = block(h)
    return net.lm_head(t.ln_f(h[:, 1]))[:, :16]


def world(seed, kind):
    torch.manual_seed(seed)
    net = GPT(GPTConfig(**cfg))
    ids, q = torch.cartesian_prod(torch.arange(32), torch.arange(16)).T
    x = torch.stack([ids + 16, q], 1)
    y = (q + ids % (4 if kind == "aligned" else 16)) % 16
    opt = torch.optim.Adam(net.parameters(), lr=0.005)
    for _ in range(500):
        i = torch.randint(len(x), (128,))
        opt.zero_grad()
        loss = ce(net(x[i])[0][:, 0, :16], y[i])
        loss.backward()
        opt.step()
    net.eval().requires_grad_(False)
    v = net.transformer.wte.weight[16:].clone()
    ref = net(x)[0][:, 0, :16]
    state = net.state_dict()
    state.pop("lm_head.weight")
    state["transformer.wte.weight"] = state["transformer.wte.weight"][:16].clone()
    config = dict(cfg, vocab_size=16)
    f = io.BytesIO()
    torch.save((config, state), f)
    base = f.getvalue()
    config, state = torch.load(io.BytesIO(base), weights_only=True)
    state["lm_head.weight"] = state["transformer.wte.weight"]
    model = GPT(GPTConfig(**config))
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    torch.testing.assert_close(predict(model, q, ids, v), ref, atol=1e-5, rtol=1e-5)
    return base, model, q, ids, y, v.numpy()


def codes(seed):
    g = np.random.default_rng(seed)
    a = (np.arange(32)[:, None] >> np.arange(5)) & 1

    def rand(d):
        return (g.choice(1 << d, 32, replace=False)[:, None] >> np.arange(d)) & 1

    w = a @ a.T % 2
    return dict(
        raw5=a,
        random16=rand(16),
        walsh16=w[:, :16] ^ a[:, 4:],
        random32=rand(32),
        repeat32=a[:, np.arange(32) % 5],
        mirror=w,
        class32=np.tile(a[:, :2], (1, 16)),
        clean=a,
    )


def pack(m, v, c):
    return (
        json.dumps([m, 32, c.shape[1]]).encode().ljust(128)
        + v.astype("<f4").tobytes()
        + np.packbits(c).tobytes()
    )


def route(b, raw):
    m, n, d = json.loads(b[:128])
    v = torch.tensor(np.frombuffer(b, "<f4", 1024, 128).reshape(n, n))
    c = np.unpackbits(np.frombuffer(b, "u1", offset=4224)).reshape(n, d).astype("f")
    x = np.unpackbits(raw, axis=1)[:, :d].astype("f")
    return torch.tensor(((2 * x - 1) @ (2 * c.T - 1)).argmax(1)), v


def run(seed, kind):
    base, net, q, i, y, v = world(seed, "aligned")
    q, i, y = [a.repeat(8) for a in (q, i, y)]
    mask = np.random.default_rng(seed + 100).random((len(i), 32)) < (
        0.15 if kind == "aligned" else 0.25
    )
    for m, c in codes(seed).items():
        d = c.shape[1]
        b = pack(m, v, c)
        raw = np.packbits(c[i.numpy()] ^ (mask[:, :d] if m != "clean" else 0), axis=1)
        j, a = route(b, raw)
        z = predict(net, q, j, a)
        ts = []
        rs = []
        for _ in range(5):
            t = time.perf_counter()
            j, a = route(b, raw)
            rs.append(time.perf_counter() - t)
            predict(net, q, j, a)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((z.argmax(1) != y).float().mean()),
            miss=float((i != j).float().mean()),
            wrong_shift=float((i % 4 != j % 4).float().mean()),
            nll=float(ce(z, y)),
            model=len(base) + len(b),
            bits=d,
            sha=hashlib.sha256(b + base).hexdigest(),
            eval_s=statistics.median(ts),
            route_s=statistics.median(rs),
            extra_mac=len(i) * 32 * d,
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
