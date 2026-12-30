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


def steer(m, h, u, v, angle):
    a = h @ u
    b = h @ v
    co = np.cos(angle) - 1
    si = np.sin(angle)
    delta = (a * co - b * si)[:, None] * u + (b * co + a * si)[:, None] * v
    if m == "rotation":
        return h + delta
    sign = (
        torch.ones_like(b)
        if m == "add"
        else b.sign()
        if m == "shear"
        else (b > 0).float()
    )
    return h + (sign * delta.norm(dim=1))[:, None] * u


def head(net, h):
    return net.lm_head(net.transformer.ln_f(h)).log_softmax(1)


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
    u = h[x[:, -1] == 15].mean(0) - h[x[:, -1] != 15].mean(0)
    u /= u.norm()
    v = h[(x[:, -1] >= 1) & (x[:, -1] <= 7)].mean(0)
    v -= u * (u @ v)
    v /= v.norm()
    q = torch.randint(16, (512, 8))
    q[:, -1] = torch.randint(1, 15, (512,))
    if kind == "stress":
        q = (q[:, [-1]] + torch.arange(-7, 1)) % 16
    pos = q[:, -1] <= 7
    for m in ["add", "rotation", "shear", "gate"]:
        f = io.BytesIO()
        torch.save((cfg, net.state_dict(), m, u.clone(), v.clone(), -0.25), f)
        buf = f.getvalue()
        config, state, mode, a, b, angle = torch.load(
            io.BytesIO(buf), weights_only=True
        )
        model = GPT(GPTConfig(**config))
        model.load_state_dict(state)
        model.eval().requires_grad_(False)
        h = hidden(model, q)
        ref = head(model, h)
        z = steer(mode, h, a, b, angle)
        pred = head(model, z)
        mag = (z - h).norm(dim=1)
        gap = (mag - (steer("rotation", h, a, b, angle) - h).norm(dim=1)).abs().max()
        kl = (ref.exp() * (ref - pred)).sum(1)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            head(model, steer(mode, hidden(model, q), a, b, angle))
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(kl[~pos].mean()),
            gain=float((pred - ref)[pos, 0].mean()),
            magnitude=float(mag.mean()),
            gap=float(gap),
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            projection_mac=512 * 48,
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
        if r["mode"] == "rotation":
            print(r)
