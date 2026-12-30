import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def block():
    return (
        torch.nn.TransformerEncoderLayer(
            16, 2, 32, 0, batch_first=True, norm_first=True
        )
        .eval()
        .requires_grad_(False)
    )


def init(m):
    if m in ("tied", "halt"):
        return []
    if m == "independent":
        return [rand(4, 16, 4) / 4, rand(4, 4, 16) / 8]
    return [
        rand(16, 4) / 4,
        rand(4, 16) / 8,
        rand(4, 4) if m == "static" else rand(16, 4) / 4,
    ]


def update(m, p, x, h, j):
    if not p:
        return h
    if m == "independent":
        return h + (h @ p[0][j]) @ p[1][j]
    a, b, c = p
    gain = c[j] if m == "static" else (x if m == "input" else h) @ c
    return h + ((h @ a) * gain.tanh()) @ b


def roll(net, m, p, x):
    h = x
    out = []
    for j in range(4):
        h = update(m, p, x, net(h), j)
        out.append(h)
    return torch.stack(out)


def pack(net, m, p):
    base = b"".join(t.numpy().tobytes() for t in net.parameters())
    return (
        json.dumps([m, len(base), 16, 2, 32, 4, [list(t.shape) for t in p]])
        .encode()
        .ljust(128)
        + base
        + b"".join(t.detach().numpy().tobytes() for t in p)
    )


def load(raw):
    m, n, *_, s = json.loads(raw[:128])
    net = block()
    torch.nn.utils.vector_to_parameters(
        torch.tensor(np.frombuffer(raw, "f", n // 4, 128)), net.parameters()
    )
    z = torch.tensor(np.frombuffer(raw, "f", offset=128 + n))
    return (
        net,
        m,
        [t.reshape(u) for t, u in zip(z.split([int(np.prod(u)) for u in s]), s)],
    )


def run(seed, kind):
    torch.manual_seed(seed)
    net = block()
    x, q = rand(256, 4, 16), rand(512, 4, 16)
    teacher = "mirror" if kind == "aligned" else "static"
    truth = init(teacher)
    y = roll(net, teacher, truth, x)
    target = roll(net, teacher, truth, q)[-1]
    h = torch.stack([net(z) for z in [x, *y[:-1]]])
    for m in ["tied", "static", "independent", "mirror", "input", "halt"]:
        torch.manual_seed(seed + 10)
        p = init(m)
        if p:
            opt = torch.optim.Adam([z.requires_grad_() for z in p], lr=0.02)
            for _ in range(250):
                opt.zero_grad()
                loss = (
                    (torch.stack([update(m, p, x, h[j], j) for j in range(4)]) - y)
                    .square()
                    .mean()
                )
                loss.backward()
                opt.step()
        raw = pack(net, m, p)
        bank = load(raw)
        pred = roll(*bank, q)
        torch.testing.assert_close(pred, roll(net, m, p, q))
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            roll(*bank, q)
            ts.append(time.perf_counter() - start)
        err = (pred - target).square().mean((2, 3))
        steps = err.argmin(0) if m == "halt" else torch.full((len(q),), 3)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(
                err[steps, torch.arange(len(q))].mean() / (target - q).square().mean()
            ),
            exit_step=float(steps.float().mean() + 1),
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(ts),
            mac=4
            * (
                4
                * (
                    4 * 16**2
                    + 2 * 16 * 32
                    + 128 * bool(p)
                    + 64 * (m in ("mirror", "input"))
                )
                + 2 * 4 * 4 * 16
            ),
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
