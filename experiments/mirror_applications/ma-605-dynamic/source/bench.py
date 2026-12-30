import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
rand = torch.randn
cost = dict(
    static=(0, 128),
    film=(128, 0),
    mirror=(16, 128),
    basis=(16, 1024),
    generated=(512, 128),
    one=(256, 128),
)


def init(m):
    a, b = rand(16, 4) / 4, rand(4, 16) / 2
    return dict(
        static=[a, b],
        film=[rand(4, 32) / 2],
        mirror=[a, b, rand(4, 4) / 2],
        basis=[rand(4, 4) / 2, rand(4, 16, 16) / 8],
        generated=[rand(4, 128) / 12, torch.cat([a.flatten(), b.flatten()])],
        one=[a, rand(4, 64) / 8, b.flatten()],
    )[m]


def generate(m, p, c):
    if m == "static":
        return None
    if m == "mirror":
        return c @ p[2]
    if m == "one":
        return c @ p[1] + p[2]
    if m == "generated":
        return c @ p[0] + p[1]
    return c @ p[0]


def forward(m, p, w, x, c):
    g = generate(m, p, c)
    y = x @ w
    if m == "static":
        return y + x @ p[0] @ p[1]
    if m == "film":
        return y * (1 + g[:, :16]) + g[:, 16:]
    if m == "mirror":
        return y + ((x @ p[0]) * g) @ p[1]
    if m == "basis":
        return y + ((x @ p[1]) * g.T[:, :, None]).sum(0)
    h = (
        x @ p[0]
        if m == "one"
        else (x[:, None] @ g[:, :64].reshape(-1, 16, 4)).squeeze(1)
    )
    return y + (h[:, None] @ g[:, -64:].reshape(-1, 4, 16)).squeeze(1)


def pack(m, p, w):
    return json.dumps([m, [list(t.shape) for t in [*p, w]]]).encode().ljust(
        128
    ) + b"".join(t.detach().numpy().tobytes() for t in [*p, w])


def load(raw):
    m, s = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "f", offset=128))
    *p, w = [u.reshape(t) for u, t in zip(z.split([int(np.prod(t)) for t in s]), s)]
    return m, p, w


def timed(f):
    f()
    ts = []
    for _ in range(7):
        start = time.perf_counter()
        f()
        ts.append(time.perf_counter() - start)
    return statistics.median(ts)


def run(seed, kind):
    torch.manual_seed(seed)
    w = rand(16, 16) / 4
    x, c = rand(5120, 16), rand(5120, 4)
    teacher = "mirror" if kind == "aligned" else "generated"
    y = forward(teacher, init(teacher), w, x, c)
    batches = torch.randint(4096, (500, 128))
    q, t = x[4096:], c[4096:]
    for m, (gen, apply) in cost.items():
        torch.manual_seed(seed + 10)
        p = init(m)
        opt = torch.optim.Adam([u.requires_grad_() for u in p], lr=0.02)
        for ix in batches:
            opt.zero_grad()
            loss = (forward(m, p, w, x[ix], c[ix]) - y[ix]).square().mean()
            loss.backward()
            opt.step()
        raw = pack(m, p, w)
        bank = load(raw)
        z = forward(*bank, q, t)
        torch.testing.assert_close(z, forward(m, p, w, q, t))
        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=float(
                (z - y[4096:]).square().mean() / (y[4096:] - q @ w).square().mean()
            ),
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=timed(lambda: forward(*bank, q, t)),
            gen_s=timed(lambda: generate(bank[0], bank[1], t)),
            gen_mac=gen,
            apply_mac=apply,
            mac=256 + gen + apply,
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
