import torch as t, torch.nn.functional as F
import sys, time, json, csv
import numpy as np
from pathlib import Path

sys.path.insert(0, "../ma-1123-kg-private/source")
from kg import dataset, codec, metrics

MODES = "comp cart gain trig rgcn mirror".split()


def init(m, n, r):
    p = [t.randn(n, 16) * 0.2, t.randn(r, 16) * 0.2, t.randn(3, 16, 16) * 0.2]
    if m == "cart":
        p.append(t.randn(3, r, 8) * 0.2)
    if m in ("gain", "trig", "mirror"):
        p.extend([t.randn(r, 8) * 0.2, t.randn(3, 8) * 0.2])
    if m == "rgcn":
        p.extend([t.randn(r, 4) * 0.2, t.randn(3, 4, 256) * 0.2])
    return p


def mask(g, i):
    return g * (t.arange(len(g)) % 3 != i)[:, None, None]


def rotate(z, c, s):
    a, b = z.chunk(2, -1)
    return t.cat([a * c - b * s, b * c + a * s], -1)


def predict(m, p, g, train=False):
    e, r, w, *a = p
    for i in range(3):
        adj = mask(g, i) if train else g
        z = e * r[:, None]
        if m == "rgcn":
            z = e @ (a[0] @ a[1][i]).reshape(-1, 16, 16)
        elif m != "comp":
            phase = a[0][i] if m == "cart" else a[0] + a[1][i]
            if m == "gain":
                z = z * (1 + phase[:, None].repeat(1, 1, 2))
            else:
                scale = z.reshape(*z.shape[:2], 2, 8).norm(dim=2)
                if m == "trig":
                    l = a[0][:, None] * scale
                    h = a[1][i] * scale
                    c = l.cos() * h.cos() - l.sin() * h.sin()
                    s = l.sin() * h.cos() + l.cos() * h.sin()
                else:
                    d = phase[:, None] * scale
                    c = d.cos()
                    s = d.sin()
                z = rotate(z, c, s)
        v = (adj.mT @ z.tanh()).sum(0) / adj.sum((0, 1)).clamp_min(1)[:, None]
        e = t.tanh(e + v @ w[i])
    return (e * r[:, None]) @ e.T


def main(stage):
    dev = stage == "development"
    rows = []
    ent, rel, y, test, known = dataset(not dev)
    g = y.float()
    weight = (~y).sum() / y.sum()
    for seed in [744] if dev else [74401, 74402, 74403]:
        for m in MODES:
            t.manual_seed(seed)
            p = [a.requires_grad_() for a in init(m, len(ent), len(rel))]
            opt = t.optim.Adam(p, lr=0.02)
            start = time.perf_counter()
            for _ in range(150):
                opt.zero_grad()
                loss = F.binary_cross_entropy_with_logits(
                    predict(m, p, g, True), g, pos_weight=weight
                )
                loss.backward()
                opt.step()
            fit = time.perf_counter() - start
            with t.no_grad():
                xs = [a.detach() for a in p] + [y.byte()]
                a, n, h, decode = codec(dict(entities=ent, relations=rel, mode=m), xs)
                graph = a.pop().float()
                z = predict(m, a, graph)
                t.testing.assert_close(z, predict(m, p, g), rtol=0, atol=0)
                start = time.perf_counter()
                for _ in range(100):
                    predict(m, a, graph)
                us = (time.perf_counter() - start) * 1e4
                N, R = len(ent), len(rel)
                mac = R * N * N * 16 + 3 * (
                    R * N * N * 16 + N * 256 + (R * 256 * (N + 4) if m == "rgcn" else 0)
                )
                masked = metrics(predict(m, a, graph, True), test, known, y)["mrr"]
                rows.append(
                    dict(
                        seed=seed,
                        mode=m,
                        bytes=n,
                        weights_B=sum(v.numel() * 4 for v in a),
                        train=int(y.sum()),
                        test=int(test.sum()),
                        steps=150,
                        masked=masked,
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
                    [r[k] for k in ("bytes", "us_all", "mrr", "hits1", "masked")]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            ),
        )


if __name__ == "__main__":
    main(sys.argv[1])
