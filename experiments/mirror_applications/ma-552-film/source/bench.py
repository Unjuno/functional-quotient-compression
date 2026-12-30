import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn
width = dict(small=8, wide=12, matched=10, mirror=8, direct=8, full=0)


def generate(m, p, h, i):
    if m == "full":
        return p[0]
    a, b, c, d = p[:4]
    v = (h @ a + b).tanh() @ c + d
    if m in ("mirror", "direct"):
        v = v.index_add(0, i, p[4] @ p[5] if m == "mirror" else p[4])
    return v


def apply(x, base, v):
    a, b = base
    g, t = v[:, None].chunk(2, -1)
    return x + (((x @ a) * (1 + g) + t).relu() @ b)


def pack(m, base, h, i, p):
    z = base + ([] if m == "full" else [h]) + p
    ix = i.numpy().astype("u1").tobytes() if m in ("mirror", "direct") else b""
    return (
        json.dumps([m, len(ix), [list(q.shape) for q in z]]).encode().ljust(128)
        + ix
        + b"".join(q.detach().numpy().tobytes() for q in z)
    )


def load(raw):
    m, k, shapes = json.loads(raw[:128])
    i = torch.tensor(np.frombuffer(raw, "u1", k, 128)).long()
    vals = torch.tensor(np.frombuffer(raw, "f", offset=128 + k))
    z = [
        q.reshape(s)
        for q, s in zip(vals.split([int(np.prod(s)) for s in shapes]), shapes)
    ]
    return z[:2], (m, z[2:] if m == "full" else z[3:], None if m == "full" else z[2], i)


def run(seed, kind):
    torch.manual_seed(seed)
    base = [rand(16, 16) / 4, rand(16, 16) / 4]
    h = rand(32, 4)
    i = torch.randperm(32)[:8]
    v = (h @ (rand(4, 8) / 2)).tanh() @ rand(8, 32) / 4
    r = rand(8, 2) @ rand(2, 32) / 2
    dense = rand(8, 32) / 2**0.5
    v[i] += r if kind == "aligned" else dense
    x, q = rand(32, 32, 16), rand(32, 128, 16)
    y, target = apply(x, base, v), apply(q, base, v)
    scale = (target - q).square().mean()
    for m, w in width.items():
        torch.manual_seed(seed + 100)
        p = (
            [rand(4, w) / 2, torch.zeros(w), rand(w, 32) / 5, torch.zeros(32)]
            if w
            else [torch.zeros(32, 32)]
        )
        if m == "mirror":
            p.extend([torch.zeros(8, 2), rand(2, 32) / 4])
        if m == "direct":
            p.append(torch.zeros(8, 32))
        opt = torch.optim.Adam([u.requires_grad_() for u in p], lr=0.025)
        for step in range(350):
            opt.zero_grad()
            pred = apply(x, base, generate(m, p, h, i))
            loss = (pred - y).square().mean()
            loss.backward()
            opt.step()
            if step == 74:
                early = float(
                    (apply(q, base, generate(m, p, h, i)) - target)
                    .square()
                    .mean()
                    .detach()
                    / scale
                )
        raw = pack(m, base, h, i, p)
        bank, args = load(raw)

        def predict():
            return apply(q, bank, generate(*args))

        pred = predict()
        assert torch.equal(pred, apply(q, base, generate(m, p, h, i)))
        times = []
        for _ in range(7):
            start = time.perf_counter()
            predict()
            times.append(time.perf_counter() - start)
        err = (pred - target).square().mean((1, 2)) / scale
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(err.mean()),
            rare=float(err[i].mean()),
            common=float(err[~torch.isin(torch.arange(32), i)].mean()),
            early=early,
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            generator_mac=32 * 36 * w + 512 * (m == "mirror"),
            backbone_mac=512,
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
