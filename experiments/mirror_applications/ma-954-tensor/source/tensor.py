import torch as t
import numpy as np
import e3nn
from e3nn import o3
import json, sys, time, hashlib, csv
from pathlib import Path

t.set_num_threads(1)
IR = "4x0e+4x1o"
TP = o3.FullyConnectedTensorProduct(
    IR, "0e+1o+2e", IR, internal_weights=False, shared_weights=False
)
D = TP.weight_numel
MODES = "native shared gain rank2 rank4 private mirror".split()


def couple(x, r, w):
    h = o3.spherical_harmonics([0, 1, 2], r, normalize=True, normalization="component")
    return TP(x, h, w[:, None].expand(-1, x.size(1), -1))


def mix(w, a):
    out = []
    for j, ins in enumerate(TP.instructions):
        block = w[j * 16 : (j + 1) * 16].reshape(4, 4)
        out.append((a[:, ins.i_in1] @ block).flatten(1))
    return t.cat(out, 1)


def init(m):
    w = t.randn(D) * 0.2
    if m == "native":
        return [w.repeat(16, 1)]
    if m == "shared":
        return [w]
    if m == "private":
        return [w, t.eye(4).repeat(16, 2, 1, 1)]
    if m.startswith("rank"):
        k = int(m[-1])
        return [w, t.randn(16, k) * 0.1, t.randn(k, D) * 0.1]
    return [w, t.zeros(16, 2, 2)]


def weights(m, p):
    w = p[0]
    if m == "native":
        return w
    if m == "shared":
        return w.expand(16, -1)
    if m == "private":
        return mix(w, p[1])
    if m.startswith("rank"):
        return w + p[1] @ p[2]
    d = p[1]
    if m == "gain":
        return mix(w, t.diag_embed((1 + d).repeat_interleave(2, -1)))
    a, b = d.cos(), d.sin()
    blocks = t.stack([a, -b, b, a], -1).reshape(16, 2, 2, 2, 2)
    return mix(w, t.einsum("btijk,il->btijlk", blocks, t.eye(2)).reshape(16, 2, 4, 4))


def pack(m, p):
    header = json.dumps(
        [e3nn.__version__, IR, "0e+1o+2e", m, [list(a.shape) for a in p]]
    ).encode()
    return header.ljust(128) + b"".join(
        a.detach().numpy().astype("<f4").tobytes() for a in p
    )


def restore(blob):
    version, ir, h, m, shapes = json.loads(blob[:128])
    a = np.frombuffer(blob, "<f4", offset=128)
    assert version == e3nn.__version__ and ir == IR and h == "0e+1o+2e"
    p = []
    for shape in shapes:
        n = np.prod(shape)
        p.append(t.from_numpy(a[:n].copy()).reshape(shape))
        a = a[n:]
    assert not len(a)
    return m, p


def world(seed, noise):
    t.manual_seed(seed)
    w = mix(t.randn(D), t.linalg.qr(t.randn(16, 2, 4, 4))[0]) + noise * t.randn(16, D)
    x = t.randn(16, 160, 16)
    r = t.randn(16, 160, 3)
    return x, r, couple(x, r, w)


def main(stage):
    dev = stage == "development"
    rows = []
    for seed in [954] if dev else [95401, 95402, 95403]:
        for noise in [0, 0.2]:
            x, r, y = world(seed, noise)
            rot = o3.rand_matrix()
            rep = o3.Irreps(IR).D_from_matrix(rot)
            shift = t.randn(3)
            for m in MODES:
                t.manual_seed(seed + 30)
                p = [v.requires_grad_() for v in init(m)]
                opt = t.optim.Adam(p, lr=0.03)
                start = time.perf_counter()
                for _ in range(300):
                    opt.zero_grad()
                    pred = couple(x[:, :32], r[:, :32], weights(m, p))
                    (pred - y[:, :32]).square().mean().backward()
                    opt.step()
                fit = time.perf_counter() - start
                with t.no_grad():
                    blob = pack(m, p)
                    args = restore(blob)
                    w = weights(*args)
                    for orig, decoded in zip(p, args[1], strict=True):
                        t.testing.assert_close(orig, decoded, rtol=0, atol=0)
                    t.testing.assert_close(w, weights(m, p), rtol=1e-6, atol=1e-6)
                    a, b, c = x[:, 32:], r[:, 32:], y[:, 32:]
                    z = couple(a, b, w)
                    eq = (
                        couple(a @ rep.T, (b @ rot.T + shift) - shift, w) - z @ rep.T
                    ).norm() / z.norm()
                    start = time.perf_counter()
                    for _ in range(20):
                        couple(a, b, weights(*args))
                    us = (time.perf_counter() - start) * 1e6 / 40960
                    rows.append(
                        dict(
                            seed=seed,
                            drift=noise,
                            mode=m,
                            bytes=len(blob),
                            train=512,
                            test=2048,
                            updates=300,
                            sh_channels=9,
                            paths=len(TP.instructions),
                            coefficients_per_edge=D,
                            fit_s=fit,
                            us=us,
                            mse=float((z - c).square().mean()),
                            error=float((z - c).norm() / c.norm()),
                            se3=float(eq),
                            sha256=hashlib.sha256(blob).hexdigest(),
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
            *[
                np.mean(
                    [
                        [r[k] for k in ("bytes", "mse", "error", "se3", "us")]
                        for r in rows
                        if r["mode"] == m and r["drift"] == d
                    ],
                    0,
                )
                .round(7)
                .tolist()
                for d in [0, 0.2]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
