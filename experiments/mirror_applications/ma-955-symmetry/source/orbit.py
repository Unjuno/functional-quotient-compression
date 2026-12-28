import torch as t
import sys, time, csv, json, hashlib
from pathlib import Path

t.set_num_threads(1)
i = t.arange(8)


def cyclic(a):
    return a[:, (i[:, None] - i) % 8]


def sink(a):
    w = a.exp()
    for _ in range(8):
        w = w / w.sum(-1, True)
        w = w / w.sum(-2, True)
    return w


shapes = {
    "native": [(16, 8, 8)],
    "shared": [(1, 8, 8)],
    "dense": [(16, 8, 8)],
    "cyclic": [(16, 8)],
    "rank2": [(1, 8, 8), (16, 2), (2, 64)],
}
shapes["mirror"] = shapes["rank2"]


def matrix(m, p):
    w = p[0]
    if m == "cyclic":
        return cyclic(w)
    if len(p) > 1:
        w = w + (p[1] @ p[2]).view(16, 8, 8)
    return w if m in ("dense", "rank2") else sink(w)


def pack(m, p):
    h = json.dumps([m, shapes[m], "float32", 8]).encode()
    assert len(h) <= 128
    return h.ljust(128) + b"".join(a.detach().numpy().tobytes() for a in p)


def unpack(b):
    m, s, _, _ = json.loads(b[:128])
    return m, [
        a.view(d)
        for a, d in zip(
            t.frombuffer(bytearray(b[128:]), dtype=t.float32).split(
                [t.Size(d).numel() for d in s]
            ),
            s,
        )
    ]


def run(stage):
    rows = []
    for seed in [955] if stage == "development" else [95501, 95502, 95503]:
        t.manual_seed(seed)
        f = cyclic(t.randn(16, 8))
        n = t.randn_like(f)
        x = t.randn(16, 320, 8)
        for drift in [0, 0.6]:
            target = sink(f + drift * n)
            y = x @ target
            for m, s in shapes.items():
                t.manual_seed(seed + 1000)
                p = [(0.05 * t.randn(d)).requires_grad_() for d in s]
                opt = t.optim.Adam(p, lr=0.05)
                start = time.perf_counter()
                for _ in range(300):
                    loss = (x[:, :64] @ matrix(m, p) - y[:, :64]).square().mean()
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                fit = time.perf_counter() - start
                with t.no_grad():
                    b = pack(m, p)
                    args = unpack(b)
                    w = matrix(*args)
                    t.testing.assert_close(w, matrix(m, p), rtol=0, atol=0)
                    a = x[:, 64:]
                    z = a @ w
                    ref = y[:, 64:]
                    start = time.perf_counter()
                    for _ in range(100):
                        a @ matrix(*args)
                    us = (time.perf_counter() - start) * 1e6 / 409600
                    rows.append(
                        dict(
                            seed=seed,
                            drift=drift,
                            mode=m,
                            bytes=len(b),
                            accuracy=float(
                                (z.argmax(-1) == ref.argmax(-1)).float().mean()
                            ),
                            mse=float((z - ref).square().mean()),
                            comm=float(
                                (w - w.roll((1, 1), (-2, -1))).norm() / w.norm()
                            ),
                            residual=float(
                                max(
                                    (w.sum(k) - 1).abs().max() for k in [-1, -2]
                                ).maximum((-w).max())
                            ),
                            train=1024,
                            test=4096,
                            updates=300,
                            mac_per_example=64,
                            generator_mac_per_batch=2048 if len(p) > 1 else 0,
                            sink_steps=8 if m in ("native", "shared", "mirror") else 0,
                            fit_s=fit,
                            us=us,
                            sha256=hashlib.sha256(b).hexdigest(),
                        )
                    )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if stage == "fresh":
        with open("RESULTS_CORE.csv", "w") as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
    for m in shapes:
        for d in [0, 0.6]:
            r = [v for v in rows if v["mode"] == m and v["drift"] == d]
            print(
                m,
                d,
                *[
                    round(sum(v[k] for v in r) / len(r), 6)
                    for k in ["bytes", "accuracy", "comm", "residual", "us"]
                ],
            )


if __name__ == "__main__":
    run(sys.argv[1])
