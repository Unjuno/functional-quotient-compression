import torch as t, numpy as np, json, time, csv, hashlib, sys
from pathlib import Path

t.set_num_threads(1)
shapes = dict(
    shared=[(1, 16)],
    private=[(32, 16)],
    plain=[(32, 16)],
    gain=[(1, 8, 2), (32, 8)],
    mirror=[(1, 8, 2), (32, 8)],
    rank8=[(32, 8), (8, 16)],
    rank5=[(32, 5), (5, 16)],
)


def bank(m, p):
    a = p[0]
    if m.startswith("rank"):
        a = a @ p[1]
    if m == "gain":
        a = a * p[1][:, :, None]
    if m == "mirror":
        v = p[1][:, :, None]
        a = a * v.cos() + a.flip(-1) * t.tensor([-1.0, 1.0]) * v.sin()
    return a.reshape(-1, 4, 4).expand(32, 4, 4)


def steer(a):
    return t.stack([a.rot90(i, (1, 2)) for i in range(4)], 1).flatten(2)


def predict(m, p, x, j):
    a = bank(m, p)
    w = steer(a) if m != "plain" else a.flatten(1)[:, None].expand(-1, 4, -1)
    return (x @ w[t.arange(32)[:, None], j].unsqueeze(-1)).squeeze(-1)


def reload(m, p):
    b = json.dumps([m, shapes[m]]).encode().ljust(96) + b"".join(
        v.detach().numpy().tobytes() for v in p
    )
    n, s = json.loads(b[:96])
    q = [
        v.view(d)
        for v, d in zip(
            t.frombuffer(bytearray(b[96:]), dtype=t.float32).split(
                [t.Size(d).numel() for d in s]
            ),
            s,
        )
    ]
    return b, n, q


def main(stage):
    rows = []
    for seed in [957] if stage == "development" else [95701, 95702, 95703]:
        t.manual_seed(seed)
        a = t.randn(32, 8, 2)
        j = (t.arange(32)[:, None] + t.arange(4)) % 4
        x = t.randn(32, 3, 32, 16)
        h = t.randn(32, 1, 256, 16)
        for unit in [False, True]:
            teacher = [t.nn.functional.normalize(a, dim=2) if unit else a]
            y = predict("private", teacher, x, j[:, 1:])
            ref = predict("private", teacher, h, j[:, :1])
            for m, s in shapes.items():
                t.manual_seed(seed + 100)
                p = [(0.3 * t.randn(d)).requires_grad_() for d in s]
                opt = t.optim.Adam(p, lr=0.04)
                start = time.perf_counter()
                for _ in range(400):
                    loss = (predict(m, p, x, j[:, 1:]) - y).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                fit = time.perf_counter() - start
                with t.no_grad():
                    b, n, q = reload(m, p)
                    z = predict(n, q, h, j[:, :1])
                    assert t.equal(z, predict(m, p, h, j[:, :1]))
                    start = time.perf_counter()
                    for _ in range(50):
                        predict(n, q, h, j[:, :1])
                    us = (time.perf_counter() - start) * 1e6 / 409600
                    rows.append(
                        dict(
                            seed=seed,
                            unit=unit,
                            mode=m,
                            bytes=len(b),
                            accuracy=float((z.sign() == ref.sign()).float().mean()),
                            mse=float((z - ref).square().mean()),
                            train=3072,
                            test=8192,
                            updates=400,
                            fit_s=fit,
                            us=us,
                            mac_per_patch=16,
                            bank_mac=512 * s[0][1] if m.startswith("rank") else 0,
                            angles=256 if m == "mirror" else 0,
                            sha256=hashlib.sha256(b).hexdigest(),
                        )
                    )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in shapes:
        print(
            m,
            *[
                np.mean(
                    [
                        [v[h] for h in ["bytes", "accuracy", "us"]]
                        for v in rows
                        if v["unit"] == u and v["mode"] == m
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for u in [False, True]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
