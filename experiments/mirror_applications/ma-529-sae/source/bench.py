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


def sae(h):
    enc = torch.nn.Linear(24, 12)
    dec = torch.nn.Linear(12, 24, bias=False)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=0.02)
    for _ in range(250):
        opt.zero_grad()
        z = enc(h).relu()
        loss = (dec(z) - h).square().mean() + 0.001 * z.mean()
        loss.backward()
        opt.step()
    return torch.nn.functional.normalize(dec.weight.detach().T, dim=1)


def pack(m, d, a, gate, seed):
    k = 8 if m == "eight" else 4
    h = json.dumps([m, k, 12, 24, 16]).encode().ljust(128)
    if m != "always":
        h += gate.numpy().astype("<f4").tobytes()
    if m in ["dense", "always"]:
        return h + d.numpy().astype("<f4").tobytes()
    g = np.random.default_rng(seed)
    ids = []
    codes = []
    for v in d.numpy():
        r = v
        idx = []
        order = g.permutation(12)
        for j in range(k):
            score = abs(a.numpy() @ r)
            score[idx] = -1
            idx.append(order[j] if m == "random" else score.argmax())
            mat = a.numpy()[idx].T
            c = np.linalg.lstsq(mat, v, rcond=None)[0]
            r = v - mat @ c
        ids.append(idx)
        codes.append(c)
    return (
        h
        + a.numpy().astype("<f4").tobytes()
        + np.array(ids, "u1").tobytes()
        + np.array(codes, "<f4").tobytes()
    )


def decode(b, h):
    m, k, n, d, t = json.loads(b[:128])
    off = 128
    if m == "always":
        fire = torch.ones(len(h), dtype=torch.bool)
    else:
        gate = torch.tensor(np.frombuffer(b, "<f4", 25, off))
        off += 100
        fire = h @ gate[:-1] > gate[-1]
    if m in ["dense", "always"]:
        v = torch.tensor(np.frombuffer(b, "<f4", offset=off).reshape(t, d))
    else:
        a = np.frombuffer(b, "<f4", n * d, off).reshape(n, d)
        off += a.nbytes
        i = np.frombuffer(b, "u1", t * k, off).reshape(t, k)
        c = np.frombuffer(b, "<f4", offset=off + i.nbytes).reshape(t, k)
        v = torch.tensor((a[i] * c[:, :, None]).sum(1))
    return h + fire[None, :, None] * v[:, None], fire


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
    train = torch.randint(16, (512, 8))
    h = hidden(net, train)
    labels = (train[:, -1] + 1) % 16
    a = sae(h)
    pos = train[:, -1] < 8
    l, r = h[pos].mean(0), h[~pos].mean(0)
    gate = torch.cat([l - r, ((l + r) @ (l - r) / 2).reshape(1)])
    d = torch.stack(
        [h[labels == i].mean(0) - h[labels != i].mean(0) for i in range(16)]
    )
    d = torch.nn.functional.normalize(d, dim=1) * 2 * h.norm(dim=1).mean()
    q = torch.randint(16, (256, 8)) if kind == "aligned" else x.repeat(16, 1)
    pos = q[:, -1] < 8
    f = io.BytesIO()
    torch.save((cfg, net.state_dict()), f)
    base = f.getvalue()
    config, state = torch.load(io.BytesIO(base), weights_only=True)
    model = GPT(GPTConfig(**config))
    model.load_state_dict(state)
    model.eval().requires_grad_(False)

    def head(z):
        return model.lm_head(model.transformer.ln_f(z)).argmax(2)

    original = head(hidden(model, q)[None])
    for m in ["dense", "always", "mirror", "random", "eight"]:
        b = pack(m, d, a, gate, seed)
        z, fire = decode(b, hidden(model, q))
        pred = head(z)
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            head(decode(b, hidden(model, q))[0])
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float((pred[:, pos] == torch.arange(16)[:, None]).float().mean()),
            false=float(fire[~pos].float().mean()),
            collateral=float((pred[:, ~pos] != original[:, ~pos]).float().mean()),
            model=len(base) + len(b),
            code=len(b),
            sha=hashlib.sha256(b + base).hexdigest(),
            eval_s=statistics.median(ts),
            reconstruct_mac=16 * 24 * dict(mirror=4, random=4, eight=8).get(m, 0),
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
