import torch as t
import numpy as np
import csv, hashlib, time, json, sys
from pathlib import Path

t.set_num_threads(1)
MODES = "linear sigmoid relu random small full mirror".split()


def data(seed):
    t.manual_seed(seed)
    x = t.randn(12, 224, 12)
    y = (
        t.nn.functional.gelu(x @ (t.randn(12, 10) * 0.3) + t.randn(12, 1, 10) * 0.5)
        * t.randn(12, 1, 10)
    ) @ t.randn(10, 12)
    return x[:, :96], y[:, :96], x[:, 96:], y[:, 96:]


def init(m):
    n = 8 if m == "small" else 24
    return [
        t.randn(12, n) * s
        for s in ([0.3, 0.3, 0.2] if m == "linear" else [0.3, 0.3, 0.2, 0.1])
    ]


def hidden(m, p, x):
    a, b, g, *rest = p
    h = x @ a
    if m != "linear":
        v = h - rest[0][:, None]
        h = h * t.sigmoid(v) if m == "sigmoid" else v.relu() if m == "relu" else v.abs()
    return h * g[:, None]


def predict(m, p, x):
    return hidden(m, p, x) @ p[1].T


def train(m, p, x, y, steps):
    p = [v.detach().requires_grad_() for v in p]
    opt = t.optim.Adam(p, lr=0.02)
    for _ in range(steps):
        opt.zero_grad()
        loss = (predict(m, p, x) - y).square().mean()
        loss.backward()
        opt.step()
    return [v.detach() for v in p]


def compact(m, p, x):
    if m in ("small", "full"):
        return p
    score = hidden(m, p, x).square().mean((0, 1)) * p[1].square().sum(0)
    j = t.randperm(24)[:8] if m == "random" else score.topk(8).indices
    return [v[:, j].contiguous() for v in p]


def pack(m, p):
    return bytes([1, MODES.index(m), p[0].shape[1]]) + b"".join(
        v.numpy().astype("<f4").tobytes() for v in p
    )


def restore(b):
    return MODES[b[1]], list(
        t.from_numpy(np.frombuffer(b, "<f4", offset=3).copy()).reshape(-1, 12, b[2])
    )


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [676] if dev else [67601, 67602, 67603]:
        x, y, q, z = data(seed)
        for m in MODES:
            t.manual_seed(seed + 100)
            start = time.perf_counter()
            p = train(m, init(m), x, y, 300)
            before = len(pack(m, p))
            p = compact(m, p, x)
            p = train(m, p, x, y, 200)
            fit_s = time.perf_counter() - start
            b = pack(m, p)
            name, r = restore(b)
            pred = predict(name, r, q)
            t.testing.assert_close(pred, predict(m, p, q), rtol=0, atol=0)
            start = time.perf_counter()
            for _ in range(100):
                predict(name, r, q)
            us = (time.perf_counter() - start) * 1e6 / 153600
            rows.append(
                dict(
                    seed=seed,
                    mode=m,
                    bytes=len(b),
                    before_B=before,
                    active=b[2],
                    mac=24 * b[2],
                    steps=500,
                    train=1152,
                    test=1536,
                    fit_s=fit_s,
                    us=us,
                    relative=float(t.linalg.norm(pred - z) / t.linalg.norm(z)),
                    sha256=hashlib.sha256(b).hexdigest(),
                )
            )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in MODES:
        print(
            m,
            np.mean(
                [
                    [r[k] for k in ("bytes", "relative", "fit_s", "us")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    main(sys.argv[1])
