import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn
o, x = torch.cartesian_prod(torch.arange(8), torch.arange(16)).T


def init(m):
    n = 8 if m == "independent" else 1
    p = [rand(n, 16, 32) * 0.2, rand(n, 32, 16) * 0.2]
    if m != "mlp":
        p.append(torch.eye(32).repeat(n, 1, 1) * 1.2)
    if m == "fullinit":
        p.append(rand(8, 32) * 0.2)
    if m in ("mirror", "persistent", "mlp"):
        p.extend([rand(8, 4) * 0.4, rand(4, 32) * 0.3])
    return p


def solve(m, p, noise, train=False):
    i = o if m == "independent" else torch.zeros_like(o)
    drive = p[0][i, x]
    z = torch.zeros_like(drive)
    if m == "fullinit":
        z = p[3][o]
    if m in ("mirror", "persistent", "mlp"):
        v = p[-2][o] @ p[-1]
        if m == "mirror":
            z = v
        else:
            drive = drive + v
    z = z + noise
    if m == "mlp":
        return drive.tanh() @ p[1][0], drive.tanh(), torch.zeros(len(x)), 1
    w = p[2]
    for step in range(1, (12 if train else 100) + 1):
        u = z @ w[0] if m != "independent" else torch.bmm(z[:, None], w[i]).squeeze(1)
        nxt = (u + drive).tanh()
        diff = nxt - z
        z = nxt
        if not train and diff.abs().max() <= 1e-5:
            break
    logits = (
        z @ p[1][0] if m != "independent" else torch.bmm(z[:, None], p[1][i]).squeeze(1)
    )
    return logits, z, (diff if train else diff.abs().amax(1)), step


def pack(m, p):
    return json.dumps([m, 100, 1e-5, [list(v.shape) for v in p]]).encode().ljust(
        128
    ) + b"".join(v.detach().numpy().tobytes() for v in p)


def load(raw):
    m, _, _, s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    return m, [t.reshape(u) for t, u in zip(z.split([int(np.prod(u)) for u in s]), s)]


def run(seed, kind):
    torch.manual_seed(seed)
    y = rand(8, 16).argsort(1).flatten()
    noise = rand(128, 32) * (0.05 if kind == "aligned" else 0.5)
    for m in ["none", "mirror", "persistent", "fullinit", "mlp", "independent"]:
        torch.manual_seed(seed + 7)
        p = init(m)
        opt = torch.optim.Adam([v.requires_grad_() for v in p], lr=0.015)
        for _ in range(400):
            opt.zero_grad()
            logits, _, delta, _ = solve(m, p, 0, True)
            loss = (
                torch.nn.functional.cross_entropy(logits, y)
                + 0.1 * delta.square().mean()
            )
            loss.backward()
            opt.step()
        raw = pack(m, p)
        bank = load(raw)
        clean, c, d, _ = solve(*bank, 0)
        z, h, r, steps = solve(*bank, noise)
        torch.testing.assert_close(h, solve(m, p, noise)[1])
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            solve(*bank, noise)
            ts.append(time.perf_counter() - start)
        ok = r <= 1e-5
        hit = z.argmax(1) == y
        keep = ok & (d <= 1e-5) & ((h - c).abs().amax(1) <= 0.001)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            acc=float((hit & ok).float().mean()),
            raw_acc=float(hit.float().mean()),
            clean=float((clean.argmax(1) == y).float().mean()),
            conv=float(ok.float().mean()),
            fail=int((~ok).sum()),
            retention=float(keep.float().mean()),
            steps=steps,
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(ts),
            mac=512
            + 1024 * steps * (m != "mlp")
            + 128 * (m in ("mirror", "persistent", "mlp")),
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
