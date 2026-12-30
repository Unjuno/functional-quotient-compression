import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
mac = dict(linear=288, softmax=300, mlp=1152, mirror=1440, untied=2016, ista=20 * 576)


def init(m, a):
    if m == "ista":
        return [a]
    if m == "mlp":
        return [
            torch.randn(12, 32) * 0.2,
            torch.zeros(32),
            torch.randn(32, 24) * 0.2,
            torch.zeros(24),
        ]
    p = [a.T.clone(), torch.zeros(24)]
    if m == "softmax":
        return p + [torch.zeros(12, 1), torch.tensor([3.0])]
    if m == "linear":
        return p
    w = a.T / torch.linalg.matrix_norm(a, 2) ** 2
    s = torch.eye(24) - a @ w
    return (
        [w, torch.full((24,), -0.01), s]
        if m == "mirror"
        else [w, torch.full((24,), -0.01), s] * 2 + [w, torch.full((24,), -0.01)]
    )


def route(m, p, x):
    if m == "ista":
        a = p[0]
        step = 1 / torch.linalg.matrix_norm(a, 2) ** 2
        z = torch.zeros(len(x), 24)
        for _ in range(20):
            z = (z + step * ((x - z @ a) @ a.T - 0.05)).relu()
    else:
        h = x @ p[0] + p[1]
        z = h.relu()
        if m == "mlp":
            z = (z @ p[2] + p[3]).relu()
        if m == "mirror":
            for _ in range(2):
                z = (h + z @ p[2]).relu()
        if m == "untied":
            for i in (3, 6):
                z = (x @ p[i] + p[i + 1] + z @ p[i - 1]).relu()
        if m == "softmax":
            v, j = h.topk(3)
            return torch.zeros_like(h).scatter_(
                1, j, v.softmax(1) * (x @ p[2] + p[3]).relu()
            )
    v, j = z.topk(3)
    return torch.zeros_like(z).scatter_(1, j, v)


def pack(m, p):
    return json.dumps([m, [list(v.shape) for v in p]]).encode().ljust(128) + b"".join(
        v.detach().numpy().astype("<f4").tobytes() for v in p
    )


def load(raw):
    m, shapes = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "<f4", offset=128))
    return m, [
        v.reshape(shape)
        for shape, v in zip(shapes, z.split([int(np.prod(shape)) for shape in shapes]))
    ]


def run(seed, kind):
    torch.manual_seed(seed)
    a, d = torch.nn.functional.normalize(torch.randn(2, 24, 12), dim=2)
    z = torch.zeros(3072, 24).scatter_(
        1, torch.rand(3072, 24).topk(3).indices, torch.rand(3072, 3) + 0.5
    )
    x = z @ a + torch.randn(3072, 12) * (0.03 if kind == "aligned" else 0.25)
    y = z @ d
    q = x[2048:]
    batches = torch.randint(2048, (600, 128))
    for m in mac:
        p = [v.clone().requires_grad_() for v in init(m, a)]
        if m != "ista":
            opt = torch.optim.Adam(p, lr=0.003)
            for ix in batches:
                opt.zero_grad()
                loss = (route(m, p, x[ix]) @ d - y[ix]).square().mean()
                loss.backward()
                opt.step()
        raw = pack(m, [d, *p])
        mode, (dec, *bank) = load(raw)
        codes = route(mode, bank, q)
        assert all(torch.equal(u, v) for u, v in zip(p, bank))
        assert torch.equal(codes, route(m, [v.detach() for v in p], q))
        pred = codes @ dec
        times = []
        for _ in range(7):
            start = time.perf_counter()
            route(mode, bank, q) @ dec
            times.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float((pred - y[2048:]).square().mean() / y[2048:].square().mean()),
            recall=float(((codes > 0) & (z[2048:] > 0)).sum() / 3072),
            active=float((codes > 0).float().sum(1).mean()),
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            router_mac=mac[m],
            decode_mac=288,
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
