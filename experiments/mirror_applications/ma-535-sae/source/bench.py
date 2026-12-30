import torch, time, statistics, json, io, sys, csv, hashlib
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn


def split():
    ids = torch.cartesian_prod(torch.arange(6), torch.arange(4), torch.arange(6))
    test = ids.sum(1) % 4 == 0
    return ids[~test], ids[test]


def init(m):
    shapes = dict(
        off=[],
        table=[(144, 24)],
        add=[(16, 24)],
        pair=[(84, 24)],
        mlp=[(16, 28), (28,), (28, 24), (24,)],
        mirror=[(16, 24, 3)],
    )
    return [
        (0.25 * rand(*s) if m in ("mirror", "mlp") else torch.zeros(s)).requires_grad_()
        for s in shapes[m]
    ]


def code(m, p, ids):
    t, l, c = ids.T
    if m == "off":
        return torch.zeros(len(t), 24)
    w = p[0]
    if m == "table":
        return w[t * 24 + l * 6 + c]
    if m == "pair":
        return w[t * 4 + l] + w[24 + l * 6 + c] + w[48 + t * 6 + c]
    ix = torch.stack([t, l + 6, c + 10], 1)
    if m == "mirror":
        return w[ix].prod(1).sum(-1)
    if m == "mlp":
        return (w[ix].sum(1) + p[1]).relu() @ p[2] + p[3]
    return w[ix].sum(1)


def features(x, ids, b):
    layers, e, d = b
    h = x + x @ layers[ids[:, 1]]
    z = (h @ e).relu()
    values, index = z.topk(4)
    return torch.zeros_like(z).scatter_(2, index, values)


def delta(z, d, c):
    return (z * c[:, None]) @ d


def run(seed, kind):
    torch.manual_seed(seed)
    tr, te = split()
    b = [rand(4, 12, 12) / 4, rand(12, 24) / 4, rand(24, 12) / 4]
    d = b[-1]
    truth = rand(16, 24, 3)
    lookup = rand(144, 24)

    def data(ids, n):
        x = rand(len(ids), n, 12)
        z = features(x, ids, b)
        c = (
            code("mirror", [truth], ids) / 3**0.5
            if kind == "aligned"
            else code("table", [lookup], ids)
        )
        return x, z, delta(z, d, c)

    _, z, y = data(tr, 32)
    x, _, target = data(te, 128)
    for m in ["off", "table", "add", "pair", "mlp", "mirror"]:
        p = init(m)
        if p:
            opt = torch.optim.Adam(p, lr=0.04)
            for _ in range(500):
                opt.zero_grad()
                loss = (delta(z, d, code(m, p, tr)) - y).square().mean()
                loss.backward()
                opt.step()
        f = io.BytesIO()
        torch.save((m, [6, 4, 6, 4], b, [u.detach() for u in p]), f)
        raw = f.getvalue()
        mode, config, bank, pars = torch.load(io.BytesIO(raw), weights_only=True)

        def predict():
            return delta(features(x, te, bank), bank[-1], code(mode, pars, te))

        pred = predict()
        times = []
        for _ in range(7):
            start = time.perf_counter()
            predict()
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((pred - target).square().mean() / target.square().mean()),
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            active=4,
            dense_mac=128 * (144 + 576) + (672 if m == "mlp" else 0),
            cp_mult=144 if m == "mirror" else 0,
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
