import sys, time, json, csv
from pathlib import Path
import torch as t, torch.nn.functional as F
import numpy as np

sys.path.insert(0, "../ma-1123-kg-private/source")
from kg import dataset, codec, ranks

MODES = "shared unconditional random full independent soft vector mirror".split()


def init(m, n, r, k):
    p = [t.randn(n, 16) * 0.2]
    if m == "independent":
        return p + [t.randn(r, 16, 16) * 0.2]
    p.extend([t.randn(r, 4) * 0.2, t.randn(4, 256) * 0.2])
    if m != "shared":
        p.append(t.randn(k, dict(full=256, vector=16).get(m, 64)) * 0.1)
    return p


def score(m, p, idx):
    e = p[0]
    if m == "independent":
        return e @ p[1] @ e.T
    z = e @ (p[1] @ p[2]).reshape(-1, 16, 16) @ e.T
    if m == "shared":
        return z
    v = p[3]
    if m == "full":
        d = e @ v.reshape(-1, 16, 16) @ e.T
    elif m == "vector":
        d = (e * v[:, None]) @ e.T
    else:
        a, b = v.reshape(-1, 2, 16, 2).unbind(1)
        d = (e @ a) @ (e @ b).mT
    if m in ("random", "mirror"):
        d = d * (z[idx] > 0)
    if m == "soft":
        d = d * z[idx].sigmoid()
    return z.index_add(0, idx, d)


def main(stage):
    dev = stage == "development"
    rows = []
    ent, rel, y, test, known = dataset(not dev)
    rare = y.sum((1, 2)) <= 12
    mask = lambda words: t.tensor(
        [any(w in name for w in words.split()) for name in rel]
    )
    groups = dict(
        rare=rare,
        common=~rare,
        travel=mask("migrant tourism student travel"),
        conflict=mask("attack military violent warning diplomatic enemy boycott"),
    )
    for seed in [749] if dev else [74901, 74902, 74903]:
        for m in MODES:
            idx = rare.nonzero().flatten()
            if m == "random":
                idx = t.randperm(len(rel), generator=t.Generator().manual_seed(seed))[
                    : len(idx)
                ]
            if m in ("shared", "independent"):
                idx = idx[:0]
            t.manual_seed(seed)
            p = [v.requires_grad_() for v in init(m, len(ent), len(rel), len(idx))]
            opt = t.optim.Adam(p, lr=0.03)
            start = time.perf_counter()
            for _ in range(200):
                opt.zero_grad()
                F.binary_cross_entropy_with_logits(
                    score(m, p, idx), y.float(), pos_weight=(~y).sum() / y.sum()
                ).backward()
                opt.step()
            fit = time.perf_counter() - start
            with t.no_grad():
                xs = [v.detach() for v in p]
                if len(idx):
                    xs.append(idx.byte())
                a, n, h, decode = codec(dict(mode=m, entities=ent, relations=rel), xs)
                ii = a.pop().long() if len(idx) else None
                z = score(m, a, ii)
                t.testing.assert_close(z, score(m, p, idx), rtol=0, atol=0)
                start = time.perf_counter()
                for _ in range(100):
                    score(m, a, ii)
                us = (time.perf_counter() - start) * 1e4
                r, q = ranks(z, test, known)
                r = r.long()
                extra = {}
                for label, g in groups.items():
                    sel = g[r]
                    extra[label + "_n"] = int(sel.sum())
                    extra[label] = (
                        float(q[sel].reciprocal().mean()) if sel.any() else None
                    )
                N = len(ent)
                R = len(rel)
                mac = (
                    R * N * 16 * (16 + N)
                    + (0 if m == "independent" else R * 1024)
                    + len(idx)
                    * dict(full=N * 16 * (16 + N), vector=N * N * 16).get(
                        m, 64 * N + 2 * N * N
                    )
                )
                rows.append(
                    dict(
                        seed=seed,
                        mode=m,
                        bytes=n,
                        private_B=(a[-1].numel() * 4 + len(idx))
                        if len(idx)
                        else (R * 1024 if m == "independent" else 0),
                        train=int(y.sum()),
                        test=int(test.sum()),
                        steps=200,
                        fit_s=fit,
                        us=us,
                        mac=mac,
                        mrr=float(q.reciprocal().mean()),
                        **extra,
                        sha256=h,
                    )
                )
    Path("runs/" + stage + ".json").write_text(json.dumps(rows, indent=2))
    if not dev:
        with open("RESULTS_CORE.csv", "w") as f:
            wr = csv.DictWriter(f, fieldnames=rows[0])
            wr.writeheader()
            wr.writerows(rows)
    print({k: v for k, v in rows[0].items() if k.endswith("_n")})
    for m in MODES:
        print(
            m,
            np.mean(
                [
                    [
                        r[k]
                        for k in (
                            "bytes",
                            "private_B",
                            "us",
                            "mrr",
                            "rare",
                            "common",
                            "travel",
                            "conflict",
                        )
                    ]
                    for r in rows
                    if r["mode"] == m
                ],
                0,
            )
            .round(4)
            .tolist(),
        )


if __name__ == "__main__":
    main(sys.argv[1])
