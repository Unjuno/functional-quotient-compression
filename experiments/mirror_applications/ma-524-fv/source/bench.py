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


def bind(m, a, n, seed, inverse=False):
    g = np.random.default_rng(seed)
    if m == "hrr":
        phase = np.exp(2j * np.pi * g.random((n, 17)))
        phase[:, [0, -1]] = 1
        return np.fft.irfft(np.fft.rfft(a) * (phase.conj() if inverse else phase))
    if m == "hadamard":
        z = (np.arange(32)[:, None] >> np.arange(5)) & 1
        return a * (1 - 2 * ((z[:n] @ z.T) % 2))
    return a * g.choice([-1, 1], (n, 32))


def pack(m, v, seed):
    n = {"map2": 2, "map8": 8}.get(m, 4)
    h = json.dumps([m, seed, n, 32, 127]).encode().ljust(128)
    if m == "int8":
        return h + np.rint(v * 127).clip(-127, 127).astype("i1").tobytes()
    if m != "full":
        v = bind(m, v.reshape(-1, n, 32), n, seed).sum(1)
    return h + v.astype("<f4").tobytes()


def load(b):
    m, seed, n, d, s = json.loads(b[:128])
    if m == "int8":
        return (
            torch.tensor(
                np.frombuffer(b, "i1", offset=128).reshape(d, d), dtype=torch.float32
            )
            / s
        )
    a = np.frombuffer(b, "<f4", offset=128).reshape(-1, d)
    if m != "full":
        a = bind(m, a[:, None], n, seed, True).reshape(d, d)
    return torch.tensor(a, dtype=torch.float32)


def run(seed, kind):
    base, model, q, ids, y, v = world(seed, kind)
    for m in ["full", "int8", "map2", "mirror", "map8", "hadamard", "hrr"]:
        b = pack(m, v, seed)
        z = load(b)
        logits = predict(model, q, ids, z)
        ts = []
        ds = []
        for _ in range(7):
            t = time.perf_counter()
            a = load(b)
            ds.append(time.perf_counter() - t)
            predict(model, q, ids, a)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(ce(logits, y)),
            acc=float((logits.argmax(1) == y).float().mean()),
            mse=float(np.mean((z.numpy() - v) ** 2)),
            model=len(base) + len(b),
            code=len(b),
            sha=hashlib.sha256(b + base).hexdigest(),
            eval_s=statistics.median(ts),
            decode_s=statistics.median(ds),
            vectors=32,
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
