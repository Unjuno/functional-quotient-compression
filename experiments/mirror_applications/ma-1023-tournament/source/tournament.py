import torch as t, numpy as np, time, sys, json, csv, hashlib
from pathlib import Path

t.set_num_threads(1)
modes = ["independent", "rank1", "post", "native", "mirror"]
signs = t.tensor([[1, 1, -1, -1], [1, -1, 1, -1], [1, -1, -1, 1]], dtype=t.float32)


def probs(x, w):
    z = t.zeros((len(w), len(x), 2, 2), dtype=t.complex64)
    z[:, :, 0, 0] = 1
    for layer in range(2):
        for j in range(4):
            b = (
                w[:, 4 * layer + j, None, None, None]
                + (x[None, :, j, None, None] if j < 2 else 0)
            ) / 2
            v = z.flip(2 + j % 2)
            if j >= 2:
                v = -1j * v
            else:
                v = v * t.tensor([-1.0, 1.0]).reshape(
                    (1, 1, 2, 1) if j == 0 else (1, 1, 1, 2)
                )
            z = z * b.cos() + v * b.sin()
        z = t.stack([z[:, :, 0], z[:, :, 1].flip(-1)], 2)
    return z.abs().square().flatten(2)


def angles(p):
    return p[0] if len(p) == 1 else p[0] @ p[1]


def train(m, x, y, seed):
    t.manual_seed(seed)
    shapes = [(3, 1), (1, 8)] if m == "rank1" else [(1 if m == "mirror" else 3, 8)]
    p = [t.randn(s, requires_grad=True) for s in shapes]
    opt = t.optim.Adam(p, lr=0.04)
    for _ in range(160):
        z = probs(x, angles(p))
        e = signs @ z[0].T if m == "mirror" else z @ signs[0]
        loss = (e - y).square().mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return [v.detach() for v in p]


def pack(m, p):
    if m == "post":
        p = [t.cat([p[0], t.zeros(1, 8)])]
    return (
        json.dumps([m, [list(a.shape) for a in p]]).encode().ljust(128)
        + bytes([2, 1, 3] if m in ("native", "mirror") else [2, 2, 2])
        + b"".join(a.numpy().tobytes() for a in p)
    )


def decode(b):
    m, sh = json.loads(b[:128])
    a = t.frombuffer(bytearray(b[131:]), dtype=t.float32)
    w = angles(
        [v.view(d) for v, d in zip(a.split([t.Size(d).numel() for d in sh]), sh)]
    )
    return m, w, signs[[dict(zip([2, 1, 3], range(3)))[i] for i in b[128:131]]]


def run(stage):
    rows = []
    for seed in [1023] if stage == "development" else [102301, 102302, 102303]:
        t.manual_seed(seed)
        x = t.rand(768, 2) * 2 - 1
        y = t.stack([x[:, 0], x[:, 1], x.prod(-1)]).sign()
        models = {}
        for m in ["independent", "rank1", "mirror"]:
            start = time.perf_counter()
            p = train(m, x[:256], y[:, :256], seed)
            models[m] = (p, time.perf_counter() - start)
        for m in modes:
            p, fit = models[dict(native="mirror", post="independent").get(m, m)]
            b = pack(m, p)
            _, w, s = decode(b)
            assert t.equal(w[: len(angles(p))], angles(p))
            post = m == "post"
            joint = len(w) == 1
            cn = 34 if post else 2
            one = 38 if post else 12
            for noise in [0, 1]:
                rng = np.random.default_rng(seed + 1)
                survival = (0.999**one * 0.99**cn) ** noise
                start = time.perf_counter()
                a = probs(x[256:], w).numpy().astype(float)
                a = survival * a / a.sum(2, keepdims=True) + (1 - survival) / 4
                if joint:
                    counts = np.stack([rng.multinomial(192, u) for u in a[0]])
                    pred = s.numpy() @ counts.T
                    accepted = 512 * 192
                else:
                    n = (
                        rng.binomial(64, 0.25, (3, 512))
                        if post
                        else np.full((3, 512), 64)
                    )
                    pred = 2 * rng.binomial(n, a[:3, :, :2].sum(-1).clip(0, 1)) - n
                    accepted = int(n.sum())
                wall = time.perf_counter() - start
                accuracy = ((pred >= 0) == (y[:, 256:].numpy() > 0)).mean(1)
                rows.append(
                    dict(
                        seed=seed,
                        noise=noise,
                        mode=m,
                        bytes=len(b),
                        accuracy=float(accuracy.mean()),
                        tasks=json.dumps(accuracy.tolist()),
                        attempts=512 * 192,
                        accepted=accepted,
                        qubits=4 if post else 2,
                        cnot=cn,
                        one=one,
                        serial_depth=cn + one,
                        load_bits=1024 if post else 0,
                        train=256,
                        test=512,
                        updates=160,
                        fit_s=fit,
                        wall_s=wall,
                        sha256=hashlib.sha256(b).hexdigest(),
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            wr = csv.DictWriter(out, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in modes:
        print(
            m,
            *[
                np.mean(
                    [
                        [
                            v[h]
                            for h in [
                                "bytes",
                                "accuracy",
                                "accepted",
                                "fit_s",
                                "wall_s",
                            ]
                        ]
                        for v in rows
                        if v["mode"] == m and v["noise"] == k
                    ],
                    0,
                )
                .round(6)
                .tolist()
                for k in [0, 1]
            ],
        )


if __name__ == "__main__":
    run(sys.argv[1])
