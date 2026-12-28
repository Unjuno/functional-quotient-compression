import torch as t
import numpy as np
import sys, time, json, csv, hashlib
from pathlib import Path

sys.path.insert(0, "../ma-676-fold/source")
from fold import data, init

MODES = "fold relu private rect unconditional sigmoid random mirror".split()


def new(m, r):
    p = [] if m == "private" else init("small")
    if r:
        p.extend([t.randn(12, 12, r) * 0.1, t.randn(12, r, 12) * 0.1])
    if m == "sigmoid":
        p.append(t.randn(12, 12, 1) * 0.1)
    return p


def predict(m, p, x):
    if m == "private":
        return (x @ p[0]) @ p[1], 1.0
    a, b, g, h, *res = p
    v = x @ a - h[:, None]
    z = (v.relu() if m in ("relu", "rect") else v.abs()) * g[:, None]
    y = z @ b.T
    if not res:
        return y, 0.0
    gate = 1.0
    if m == "mirror":
        gate = v.gather(-1, z.abs().argmax(-1, keepdim=True)) < 0
    if m == "random":
        gate = x[:, :, :1] < 0
    if m == "sigmoid":
        gate = (x @ res[2]).sigmoid()
    return y + gate * ((x @ res[0]) @ res[1]), gate


def pack(m, r, p):
    return bytes([1, MODES.index(m), r]) + b"".join(
        a.detach().numpy().astype("<f4").tobytes() for a in p
    )


def restore(b):
    m = MODES[b[1]]
    r = b[2]
    shapes = [] if m == "private" else [(12, 8)] * 4
    if r:
        shapes.extend([(12, 12, r), (12, r, 12)])
    if m == "sigmoid":
        shapes.append((12, 12, 1))
    p = []
    a = np.frombuffer(b, "<f4", offset=3)
    for shape in shapes:
        n = np.prod(shape)
        p.append(t.from_numpy(a[:n].copy()).reshape(shape))
        a = a[n:]
    assert not len(a)
    return m, p


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [677] if dev else [67701, 67702, 67703]:
        x, y, q, z = data(seed)
        for m in MODES:
            for r in (
                [0] if m in ("fold", "relu") else [8] if m == "private" else [1, 2, 4]
            ):
                t.manual_seed(seed + 200)
                p = [v.requires_grad_() for v in new(m, r)]
                opt = t.optim.Adam(p, lr=0.02)
                start = time.perf_counter()
                for _ in range(500):
                    opt.zero_grad()
                    loss = (predict(m, p, x)[0] - y).square().mean()
                    loss.backward()
                    opt.step()
                fit_s = time.perf_counter() - start
                with t.no_grad():
                    b = pack(m, r, p)
                    name, w = restore(b)
                    out, g = predict(name, w, q)
                    t.testing.assert_close(out, predict(m, p, q)[0], rtol=0, atol=0)
                    start = time.perf_counter()
                    for _ in range(50):
                        predict(name, w, q)
                    us = (time.perf_counter() - start) * 1e6 / 76800
                    rows.append(
                        dict(
                            seed=seed,
                            mode=m,
                            rank=r,
                            bytes=len(b),
                            private_B_task=r * 96,
                            mac=24 * r + 192 * (m != "private") + 12 * (m == "sigmoid"),
                            train=1152,
                            test=1536,
                            updates=500,
                            fit_s=fit_s,
                            us=us,
                            gate=float(t.as_tensor(g).float().mean()),
                            error=float(t.linalg.norm(out - z) / t.linalg.norm(z)),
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
            [
                np.mean(
                    [
                        [a[k] for k in ("bytes", "error", "gate", "us")]
                        for a in rows
                        if a["mode"] == m and a["rank"] == r
                    ],
                    0,
                )
                .round(4)
                .tolist()
                for r in sorted({a["rank"] for a in rows if a["mode"] == m})
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
