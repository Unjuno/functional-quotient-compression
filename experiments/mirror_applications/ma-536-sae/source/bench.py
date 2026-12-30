import torch, time, statistics, json, sys, csv, hashlib, numpy as np
from pathlib import Path

torch.set_num_threads(1)
sizes = dict(
    small=(8, 0),
    wide=(24, 0),
    matched=(20, 0),
    private=(0, 10),
    one=(8, 1),
    mirror=(8, 2),
)


def init(s, r):
    def atoms(t, k):
        return [
            torch.randn(t, 12, k) / 12**0.5,
            torch.zeros(t, 1, k),
            torch.randn(t, k, 12) / 3,
        ]

    return [*atoms(1, s), torch.ones(8, 1, s), *atoms(8, r)]


def forward(x, p):
    a, b, d, g, u, v, w = p
    return (((x @ a + b).relu() * g) @ d) + ((x @ u + v).relu() @ w)


def pack(s, r, p):
    return json.dumps([8, 12, s, r]).encode().ljust(128) + b"".join(
        q.detach().numpy().astype("<f4").tobytes() for q in p
    )


def load(raw):
    t, n, s, r = json.loads(raw[:128])
    z = torch.tensor(np.frombuffer(raw, "<f4", offset=128))
    shapes = [
        (1, n, s),
        (1, 1, s),
        (1, s, n),
        (t, 1, s),
        (t, n, r),
        (t, 1, r),
        (t, r, n),
    ]
    return [
        v.reshape(shape)
        for shape, v in zip(shapes, z.split([int(np.prod(shape)) for shape in shapes]))
    ]


def run(seed, kind):
    torch.manual_seed(seed)
    p = init(8, 2)
    p[3].uniform_(0.5, 1.5)
    p[4] = torch.nn.functional.normalize(p[4], dim=1)
    p[5].fill_(-1.25)
    p[6] *= 3
    if kind == "stress":
        for i in (4, 6):
            p[i] = p[i][:1].expand_as(p[i])
    x = torch.randn(8, 192, 12)
    q = torch.randn(8, 512, 12)
    y = forward(x, p)
    target = forward(q, p)
    rare = (q @ p[4] + p[5]).amax(-1) > 0
    for m, (s, r) in sizes.items():
        torch.manual_seed(seed + 100)
        params = [w.requires_grad_() for w in init(s, r)]
        opt = torch.optim.Adam(params, lr=0.025)
        for _ in range(400):
            opt.zero_grad()
            loss = (forward(x, params) - y).square().mean()
            loss.backward()
            opt.step()
        raw = pack(s, r, params)
        bank = load(raw)
        pred = forward(q, bank)
        assert torch.equal(pred, forward(q, params))
        times = []
        for _ in range(7):
            start = time.perf_counter()
            forward(q, bank)
            times.append(time.perf_counter() - start)

        def nmse(ix):
            return float(
                (pred - target)[ix].square().mean() / target[ix].square().mean()
            )

        yield dict(
            seed=seed,
            kind=kind,
            mode=m,
            error=nmse(slice(None)),
            rare=nmse(rare),
            common=nmse(~rare),
            events=int(rare.sum()),
            model=len(raw),
            sha=hashlib.sha256(raw).hexdigest(),
            eval_s=statistics.median(times),
            mac=24 * (s + r),
            gain_mult=s,
            private_atoms=r,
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
