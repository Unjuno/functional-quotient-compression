import torch as t, torch.nn.functional as F
import sys, time, json, csv
import numpy as np
from pathlib import Path

sys.path.insert(0, "../ma-1123-kg-private/source")
from kg import dataset, codec, metrics

MODES = "distmult comp gain relu linear rgcn mirror".split()


def init(m, n, r):
    p = [t.randn(n, 16) * 0.2, t.randn(r, 16) * 0.2]
    if m == "rgcn":
        return p + [t.randn(r, 4) * 0.2, t.randn(4, 256) * 0.2]
    if m != "distmult":
        p.append(t.randn(16, 16) * 0.2)
    if m in ("gain", "relu", "linear", "mirror"):
        p.append(t.randn(r, 8) * 0.2)
    return p


def transform(m, z, c):
    if m == "gain":
        return z * (1 + c[:, None].repeat_interleave(2, 2))
    if m == "relu":
        return (z + c[:, None].repeat_interleave(2, 2)).relu()
    v = z.reshape(*z.shape[:2], 8, 2)
    u = t.stack([c.cos(), c.sin()], -1)[:, None]
    d = (u * v).sum(-1, keepdim=True)
    if m == "mirror":
        d = d.clamp_max(0)
    return (v - 2 * d * u).flatten(-2)


def predict(m, p, g):
    e, r, *a = p
    if m != "distmult":
        if m == "rgcn":
            z = e @ (a[0] @ a[1]).reshape(-1, 16, 16)
        else:
            z = e * r[:, None]
            if m != "comp":
                z = transform(m, z, a[1])
        v = (g.mT @ z).sum(0) / g.sum((0, 1)).clamp_min(1)[:, None]
        e = t.tanh(e + (v if m == "rgcn" else v @ a[0]))
    return (e * r[:, None]) @ e.T


def main(stage):
    dev = stage == "development"
    rows = []
    ent, rel, y, test, known = dataset(not dev)
    g = y.float()
    weight = (~y).sum() / y.sum()
    for seed in [743] if dev else [74301, 74302, 74303]:
        for m in MODES:
            t.manual_seed(seed)
            p = [a.requires_grad_() for a in init(m, len(ent), len(rel))]
            opt = t.optim.Adam(p, lr=0.03)
            start = time.perf_counter()
            for _ in range(200):
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(
                    predict(m, p, g), g, pos_weight=weight
                )
                loss.backward()
                opt.step()
            fit = time.perf_counter() - start
            with t.no_grad():
                xs = [a.detach() for a in p] + ([] if m == "distmult" else [y.byte()])
                a, n, h, decode = codec(dict(entities=ent, relations=rel, mode=m), xs)
                graph = a.pop().float() if m != "distmult" else None
                z = predict(m, a, graph)
                t.testing.assert_close(z, predict(m, p, g), rtol=0, atol=0)
                start = time.perf_counter()
                for _ in range(100):
                    predict(m, a, graph)
                us = (time.perf_counter() - start) * 1e4
                N, R = len(ent), len(rel)
                mac = R * N * N * 16 + (
                    0
                    if m == "distmult"
                    else R * N * N * 16
                    + (R * 256 * (N + 4) if m == "rgcn" else N * 256)
                )
                rows.append(
                    dict(
                        seed=seed,
                        mode=m,
                        bytes=n,
                        weights_B=sum(v.numel() * 4 for v in a),
                        train=int(y.sum()),
                        test=int(test.sum()),
                        steps=200,
                        matrix_mac=mac,
                        fit_s=fit,
                        us_all=us,
                        decode_s=decode,
                        sha256=h,
                        **metrics(z, test, known, y),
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
                    [r[k] for k in ("bytes", "us_all", "mrr", "hits1")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    main(sys.argv[1])
