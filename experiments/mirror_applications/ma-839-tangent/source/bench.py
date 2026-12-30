import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def pack(*p):
    return json.dumps([list(u.shape) for u in p]).encode().ljust(128) + b"".join(
        u.numpy().tobytes() for u in p
    )


def load(raw):
    s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return [v.reshape(t) for t, v in zip(s, z.split([int(np.prod(t)) for t in s]))]


def timed(fn):
    result = fn()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - start)
    return result, statistics.median(ts)


i, j = torch.cartesian_prod(torch.arange(12), torch.arange(6)).T
seen = (i + j) % 3 != 0


def net(x, w):
    for a in w.unbind(1):
        x = x + 0.25 * (x @ a).tanh()
    return x


def linear(x, w, d):
    y = torch.zeros_like(x)
    for a, b in zip(w.unbind(1), d.unbind(1)):
        t = (x @ a).tanh()
        y = y + 0.25 * (1 - t * t) * (y @ a + x @ b)
        x = x + 0.25 * t
    return x + y


def decode(p, m):
    w = p[0]
    if m == "base":
        return torch.zeros(12, 6, 8, 8)
    if m == "full":
        return p[1]
    a = p[1][i]
    if m != "task":
        a = a + p[1][12 + j]
    if len(p) == 3:
        a = a @ p[2]
    return a.view(12, 6, 8, 8)


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(1, 6, 8, 8) * 0.2
    a = rand(12, 4) @ rand(4, 64) * 0.04
    b = rand(12, 6, 8, 8) * 0.08
    x = rand(12, 128, 8)
    target = net(x, w + (a.view(12, 1, 8, 8) if kind == "aligned" else b))
    d = torch.zeros_like(b, requires_grad=True)
    for _ in range(50):
        loss = (net(x, w + d) - target).square().mean((1, 2)).sum()
        d = (d - torch.autograd.grad(loss, d)[0]).detach().requires_grad_()
    d = d.detach()
    x = rand(12, 256, 8)
    ref = net(x, w + d)
    denom = (ref - net(x, w)).norm()
    lin = ((linear(x, w, d) - ref).norm() / denom).item()
    v = d.flatten(2).reshape(72, 64)[seen]
    r = torch.linalg.svd(v, full_matrices=False).Vh[:4]
    q = torch.linalg.qr(rand(64, 4)).Q.T
    u = torch.eye(12)[i][seen]
    c = torch.linalg.pinv(torch.cat([u, torch.eye(6)[j][seen]], 1)) @ v
    for m, t in dict(
        full=[d],
        mirror=[c @ r.T, r],
        random=[c @ q.T, q],
        add=[c],
        task=[torch.linalg.pinv(u) @ v],
        base=[],
    ).items():
        raw = pack(w, *t)
        p = load(raw)
        z = decode(p, m)
        y, e = timed(lambda: net(x, p[0] + decode(p, m)))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=(
                (z - d).flatten(2).reshape(72, 64)[~seen].norm()
                / d.reshape(72, 64)[~seen].norm()
            ).item(),
            output=((y - ref).norm() / denom).item(),
            linear=lin,
            model=len(raw),
            mac=12 * 256 * 384 + (72 * 256 if len(t) == 2 else 0),
            eval_s=e,
            sha=hashlib.sha256(raw).hexdigest(),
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
