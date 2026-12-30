import numpy as np, json, time, statistics, hashlib, sys, csv
from pathlib import Path


def pack(m, ids, p):
    h = json.dumps([m, ids, [a.shape for a in p]], separators=(",", ":")).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(a.astype("<f4").tobytes() for a in p)


def load(b):
    m, ids, shapes = json.loads(b[:128])
    i = 128
    parts = []
    for shape in shapes:
        a = np.frombuffer(b, "<f4", int(np.prod(shape)), i).reshape(shape)
        parts.append(a)
        i += a.nbytes
    assert i == len(b)
    return m, ids, parts


import torch

torch.set_num_threads(1)


def components(x, p):
    base, a, b, k, v, d, u = p
    return x @ base, torch.stack(
        [x @ a @ b, torch.softmax(x @ k / 4, 1) @ v, torch.tanh(x @ d) @ u], 1
    )


def gate(m, x, p):
    if m == "static":
        return p[0].expand(len(x), 3).softmax(1)
    z = x @ p[0]
    if m == "mirror":
        z = z @ p[1]
    if m == "reduced":
        z = torch.cat([z, torch.zeros_like(z[:, :1])], 1)
    return z.sigmoid() if m == "sigmoid" else z.softmax(1)


def decode(buf, x):
    m, _, parts = load(buf)
    p = [torch.tensor(a) for a in parts]
    y, c = components(x, p[:7])
    g = gate(m, x, p[7:])
    return y + (c * g[:, :, None]).sum(1), g


def run(seed, kind):
    torch.manual_seed(seed)
    p = [torch.randn(16, 16) / 4] + [
        torch.randn(*s) / 4 for s in [(16, 4), (4, 16)] * 3
    ]
    x = torch.randn(3072, 16)
    base, c = components(x, p)
    a = torch.randn(16, 1) / 4
    w = torch.randn(16, 3) / 2
    truth = (
        x @ a @ torch.tensor([[-2.0, 0, 2]]) if kind == "aligned" else x @ w
    ).softmax(1)
    target = (truth[:, :, None] * c).sum(1)
    y = target[:1024] + 0.05 * torch.randn(1024, 16)
    for m in ["static", "softmax", "sigmoid", "mirror", "reduced"]:
        shapes = {
            "static": [(1, 3)],
            "mirror": [(16, 1), (1, 3)],
            "reduced": [(16, 2)],
        }.get(m, [(16, 3)])
        params = [(0.1 * torch.randn(*s)).requires_grad_() for s in shapes]
        start = time.perf_counter()
        opt = torch.optim.Adam(params, lr=0.05)
        for _ in range(300):
            opt.zero_grad()
            g = gate(m, x[:1024], params)
            loss = ((c[:1024] * g[:, :, None]).sum(1) - y).square().mean()
            loss.backward()
            opt.step()
        buf = pack(m, [], [a.detach().numpy() for a in p + params])
        fit = time.perf_counter() - start
        q = x[1024:]
        pred, g = decode(buf, q)
        ts = []
        for _ in range(11):
            t = time.perf_counter()
            decode(buf, q)
            ts.append(time.perf_counter() - t)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((pred - base[1024:] - target[1024:]).square().mean()),
            match=float((g.argmax(1) == truth[1024:].argmax(1)).float().mean()),
            model=len(buf),
            sha=hashlib.sha256(buf).hexdigest(),
            eval_s=statistics.median(ts),
            fit_s=fit,
            mac=2048
            * (640 + 48 + (0 if m == "static" else sum(a.numel() for a in params))),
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
