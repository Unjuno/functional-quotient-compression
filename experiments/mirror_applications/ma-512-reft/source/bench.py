import numpy as np, json, time, statistics, hashlib, sys, csv, io, torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "third_party/nanoGPT"))
from model import GPT, GPTConfig

torch.set_num_threads(1)
ce = torch.nn.functional.cross_entropy
cfg = dict(
    block_size=8, vocab_size=16, n_layer=4, n_head=2, n_embd=24, bias=False, dropout=0.0
)


def forward(net, x, d=None):
    t = net.transformer
    h = t.wte(x) + t.wpe(torch.arange(8))
    states = []
    if d is not None:
        h = h.repeat(len(d), 1, 1)
    for j, block in enumerate(t.h):
        h = block(h)
        if d is not None:
            h[:, -1] += d[:, j].repeat_interleave(len(x), 0)
        states.append(h[:, -1].clone())
    return net.lm_head(t.ln_f(h[:, -1])).log_softmax(1).reshape(
        -1, len(x), 16
    ), torch.stack(states, 1)


def codes(m, d):
    if m == "private":
        return [d]
    if m == "tied":
        return [d.mean(1, keepdim=True)]
    k = {"scale": 1, "rank4": 4, "mirror": 8}[m]
    u, s, v = torch.linalg.svd(
        d if m == "scale" else d.flatten(0, 1), full_matrices=False
    )
    return [u[..., :k] * s[..., None, :k], v[..., :k, :]]


def pack(m, p):
    h = json.dumps([m, [list(a.shape) for a in p]]).encode().ljust(128)
    return h + b"".join(a.numpy().astype("<f4").tobytes() for a in p)


def load(b):
    m, sh = json.loads(b[:128])
    p = []
    off = 128
    for shape in sh:
        a = np.frombuffer(b, "<f4", int(np.prod(shape)), off).reshape(shape)
        off += a.nbytes
        p.append(torch.tensor(a))
    assert off == len(b)
    return p[0].expand(-1, 4, -1) if len(p) == 1 else (p[0] @ p[1]).reshape(8, 4, 24)


def kl(p, q):
    return float((p.exp() * (p - q)).sum(-1).mean())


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
    _, h = forward(net, x)
    labels = (x[:, -1] + 1) % 16
    d = torch.stack([h[labels == i].mean(0) - h[labels != i].mean(0) for i in range(8)])
    d = 0.1 * torch.nn.functional.normalize(d, dim=-1)
    f = io.BytesIO()
    torch.save((cfg, net.state_dict()), f)
    base = f.getvalue()
    config, state = torch.load(io.BytesIO(base), weights_only=True)
    model = GPT(GPTConfig(**config))
    model.load_state_dict(state)
    model.eval().requires_grad_(False)
    q = x if kind == "aligned" else torch.randint(16, (64, 8))
    ref = forward(model, q)[0]
    target = forward(model, q, d)[0]
    eye = torch.eye(4)
    layers = [forward(model, q, d * mask[:, None])[0] for mask in eye]
    for m in ["private", "tied", "scale", "rank4", "mirror"]:
        t = time.perf_counter()
        p = codes(m, d)
        b = pack(m, p)
        fit = time.perf_counter() - t
        z = load(b)
        y = forward(model, q, z)[0]
        ts = []
        for _ in range(7):
            t = time.perf_counter()
            forward(model, q, load(b))
            ts.append(time.perf_counter() - t)
        layer = [
            kl(l, forward(model, q, z * mask[:, None])[0])
            for l, mask in zip(layers, eye)
        ]
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=kl(target, y),
            gain=float((y - ref).diagonal(dim1=0, dim2=2).mean()),
            layer_kl=layer,
            model=len(base) + len(b),
            steering=len(b),
            sha=hashlib.sha256(b + base).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            projection_mac=0 if len(p) == 1 else 32 * 24 * p[0].shape[-1],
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
