import sys, time, csv, json
import numpy as np
from pathlib import Path
import torch as t, torch.nn.functional as F

sys.path.insert(0, "../ma-1123-kg-private/source")
from kg import dataset, codec, ranks

WIDTH = dict(full=256, vector=16, diagonal=8, tangent=8, complex=16, mirror=8)


def score(m, e, w):
    if m == "full":
        return e @ w.reshape(-1, 16, 16) @ e.T
    if m in ("vector", "diagonal"):
        return (e * (w if m == "vector" else w.repeat(1, 2))[:, None]) @ e.T
    a, b = e.chunk(2, 1)
    if m == "complex":
        c, s = w.chunk(2, 1)
    elif m == "tangent":
        c, s = t.ones_like(w), w
    else:
        c, s = w.cos(), w.sin()
    c = c[:, None]
    s = s[:, None]
    return t.cat([a * c - b * s, b * c + a * s], 2) @ e.T


def fit(m, y, e=None):
    base = e is None
    if base:
        e = (t.randn(y.size(1), 16) * 0.2).requires_grad_()
    w = (
        t.randn(len(y), WIDTH[m]) * 0.2 if base else t.zeros(len(y), WIDTH[m])
    ).requires_grad_()
    opt = t.optim.Adam([e, w] if base else [w], lr=0.03 if base else 0.05)
    weight = (~y).sum() / y.sum()
    for _ in range(200 if base else 80):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(
            score(m, e, w), y.float(), pos_weight=weight
        ).backward()
        opt.step()
    return e.detach(), w.detach()


def split(y, seed, fold):
    ids = (y.sum((1, 2)) >= 12).nonzero().flatten()[9 * fold : 9 * fold + 9]
    assert len(ids) == 9
    keep = t.ones(len(y), dtype=t.bool)
    keep[ids] = False
    rng = np.random.default_rng(seed)
    order = t.zeros_like(y[ids], dtype=t.long)
    for z, a in zip(y[ids], order):
        a[z] = t.tensor(rng.permutation(int(z.sum())) + 1)
    return ids, keep, order


def main(stage):
    dev = stage == "development"
    rows = []
    ent, rel, y, *_ = dataset(False)
    for fold, seed in [(0, 746)] if dev else enumerate([74601, 74602, 74603], 1):
        ids, keep, order = split(y, seed, fold)
        t.manual_seed(seed)
        start = time.perf_counter()
        e, s = fit("vector", y[keep])
        train_s = time.perf_counter() - start
        for n in [1, 4, 8]:
            support = (order > 0) & (order <= n)
            for m in WIDTH:
                start = time.perf_counter()
                _, w = fit(m, support, e)
                adapt = time.perf_counter() - start
                a, size, h, decode = codec(
                    dict(entities=ent, relations=rel, new=ids.tolist(), mode=m),
                    [e, s, w],
                )
                z = score(m, a[0], a[2])
                t.testing.assert_close(z, score(m, e, w), rtol=0, atol=0)
                start = time.perf_counter()
                for _ in range(100):
                    score(m, a[0], a[2])
                us = (time.perf_counter() - start) * 1e4
                _, rank = ranks(z, order > 8, y[ids])
                rows.append(
                    dict(
                        seed=seed,
                        mode=m,
                        shots=n,
                        bytes=size,
                        code_B=4 * WIDTH[m],
                        train=int(y[keep].sum()),
                        query=len(rank),
                        steps=280,
                        train_s=train_s,
                        adapt_s=adapt,
                        decode_s=decode,
                        us=us,
                        matrix_mac=len(ids)
                        * len(ent)
                        * 16
                        * (len(ent) + 16 * (m == "full")),
                        mrr=float(rank.reciprocal().mean()),
                        hits1=float((rank == 1).float().mean()),
                        sha256=h,
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    for m in WIDTH:
        print(
            m,
            *[
                np.mean(
                    [
                        [r[k] for k in ("bytes", "mrr", "hits1", "us")]
                        for r in rows
                        if r["mode"] == m and r["shots"] == n
                    ],
                    0,
                )
                .round(4)
                .tolist()
                for n in [1, 4, 8]
            ],
        )


if __name__ == "__main__":
    main(sys.argv[1])
