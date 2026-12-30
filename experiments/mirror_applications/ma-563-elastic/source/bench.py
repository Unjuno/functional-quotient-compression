import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def f(x, p, w):
    a, b, g = p
    if g.shape[1] == 12 and a.shape[1] != 12:
        x = x + g[:, None]
    z = (x @ a[:, :w]).relu()
    if g.shape[1] not in (0, 12):
        z = z * g[:, None, :w]
    return z @ b[:w]


def select(lo, hi, y):
    score = ((lo - y).square() - (hi - y).square()).mean((1, 2))
    return torch.zeros(8, dtype=torch.long).scatter_(0, score.topk(4).indices, 1)


def pack(m, p, s):
    a, b, g = p
    w = a.shape[1]
    elastic = m not in ("fixed", "large")
    raw = json.dumps([m, w, 8, 12, g.shape[1]]).encode().ljust(128)
    if elastic:
        raw += np.packbits(s.numpy()).tobytes()
    data = [a, b] + [
        g[i, : (8 if elastic and not s[i] and g.shape[1] == 24 else w)]
        for i in range(8)
    ]
    return raw + b"".join(t.detach().numpy().tobytes() for t in data)


def load(raw):
    m, w, n, d, k = json.loads(raw[:128])
    elastic = m not in ("fixed", "large")
    s = (
        torch.tensor(np.unpackbits(np.frombuffer(raw, "u1", 1, 128))).long()
        if elastic
        else None
    )
    z = torch.tensor(np.frombuffer(raw, "f", offset=128 + int(elastic)))
    a, b = z[: 12 * w].reshape(12, w), z[12 * w : 24 * w].reshape(w, 12)
    z = z[24 * w :]
    g = torch.zeros(n, k)
    for i in range(n):
        l = 8 if elastic and not s[i] and k == 24 else k
        g[i, :l] = z[:l]
        z = z[l:]
    assert not len(z)
    return [a, b, g], s


def predict(x, p, s):
    if s is None:
        return f(x, p, p[0].shape[1])
    y = torch.empty_like(x)
    for j, w in enumerate([8, 24]):
        ix = s == j
        y[ix] = f(x[ix], [*p[:2], p[2][ix]], w)
    return y


def run(seed, kind):
    torch.manual_seed(seed)
    truth = (torch.randperm(8) < 4).long()
    teacher = [rand(12, 24) / 12**0.5, rand(24, 12) / 4, torch.rand(8, 24) * 1.4 + 0.3]
    x, v, q = [rand(8, n, 12) for n in (128, 64, 512)]
    y, t, target = [
        predict(u, teacher, truth) if kind == "aligned" else f(u, teacher, 16)
        for u in (x, v, q)
    ]
    for m in ["arch", "fixed", "mirror", "random", "large", "bias"]:
        torch.manual_seed(seed + 10)
        w = 16 if m == "fixed" else 24
        p = [
            rand(12, w) / 12**0.5,
            rand(w, 12) / 4,
            torch.empty(8, 0)
            if m == "arch"
            else torch.zeros(8, 12)
            if m == "bias"
            else torch.ones(8, w),
        ]
        widths = [w] if m in ("fixed", "large") else [8, 24]
        opt = torch.optim.Adam([z.requires_grad_() for z in p], lr=0.025)
        for _ in range(350):
            opt.zero_grad()
            loss = sum((f(x, p, l) - y).square().mean() for l in widths) / len(widths)
            loss.backward()
            opt.step()
        s = select(f(v, p, 8), f(v, p, w), t) if len(widths) == 2 else None
        if m == "random":
            s = (torch.randperm(8) < 4).long()
        raw = pack(m, p, s)
        bank = load(raw)
        pred = predict(q, *bank)
        torch.testing.assert_close(pred, predict(q, p, s))
        times = []
        for _ in range(7):
            start = time.perf_counter()
            predict(q, *bank)
            times.append(time.perf_counter() - start)
        width = 24 if m == "large" else 16
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((pred - target).square().mean() / target.square().mean()),
            match=float((s == truth).float().mean())
            if s is not None and kind == "aligned"
            else -1,
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            mac=24 * width,
            gain_mult=0 if m in ("arch", "bias") else width,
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
