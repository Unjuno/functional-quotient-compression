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


def trajectory(a, s, p):
    x = torch.ones_like(a)
    h = torch.zeros(*a.shape, 8)
    losses = []
    for _ in range(8):
        g = a * x
        if len(p) == 4:
            w, b, v, c = p
            h = torch.tanh(
                torch.cat(
                    [h, g.unsqueeze(-1).asinh(), s.expand_as(g).log().unsqueeze(-1)], -1
                )
                @ w
                + b
            )
            rate = (h @ v + c).sigmoid() * (1.95 / s)
        elif p:
            rate = (p[0] + p[1] * s.log()).sigmoid() * (1.95 / s)
        else:
            rate = 1.66667 / s
        x = x - rate * g
        losses.append((a * x.square()).mean(-1) / a.mean(-1))
    return torch.stack(losses)


def fit(scales, m):
    torch.manual_seed(91)
    p = (
        [rand(10, 8) * 0.1, torch.zeros(8), rand(8) * 0.1, torch.zeros(1)]
        if m != "scalar"
        else [torch.zeros(1), torch.zeros(1)]
    )
    opt = torch.optim.Adam([u.requires_grad_() for u in p], lr=0.03)
    for _ in range(120):
        a = scales * (0.2 + 0.8 * torch.rand(len(scales), 64))
        loss = trajectory(a, torch.full_like(scales, 8) if m == "shared" else scales, p)
        opt.zero_grad()
        (loss + 1e-7).log().mean().backward()
        opt.step()
    return [u.detach() for u in p]


def run(seed, kind):
    torch.manual_seed(seed)
    s = 2 ** (torch.arange(3.0)[:, None] + 0.5)
    u = torch.rand(3, 2048)
    a = s * (0.2 + 0.8 * u if kind == "aligned" else 10 ** (-2 * u))
    scales = 2 ** torch.arange(4.0)[:, None]
    for m in ["shared", "independent", "scalar", "mirror", "wrong", "oracle"]:
        start = time.perf_counter()
        if m == "independent":
            params = [
                torch.stack(v) for v in zip(*(fit(t[None], m) for t in scales))
            ] + [scales]
        elif m == "oracle":
            params = []
        elif m == "wrong":
            params = saved
        else:
            params = fit(scales, m)
        if m == "mirror":
            saved = params
        train = time.perf_counter() - start
        raw = pack(*params, torch.ones(1))
        p = load(raw)[:-1]

        def evaluate():
            if m == "independent":
                return torch.stack(
                    [
                        trajectory(
                            x, t, [v[int((p[-1] <= t).sum()) - 1] for v in p[:-1]]
                        )
                        for x, t in zip(a, s)
                    ],
                    1,
                )
            return trajectory(
                a,
                s.flip(0)
                if m == "wrong"
                else torch.full_like(s, 8)
                if m == "shared"
                else s,
                p,
            )

        e = evaluate()[-1]
        ts = []
        for _ in range(7):
            start = time.perf_counter()
            evaluate()
            ts.append(time.perf_counter() - start)
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(e.mean()),
            worst=float(e.max()),
            model=len(raw),
            opt=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            train_s=train,
            eval_s=statistics.median(ts),
            controller_mac=1 if m == "scalar" else 0 if m == "oracle" else 88,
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
