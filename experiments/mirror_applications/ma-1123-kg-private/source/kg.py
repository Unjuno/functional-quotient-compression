import torch as t, torch.nn.functional as F
import numpy as np, hashlib, sys, json, csv
from pathlib import Path
from time import perf_counter as clock
from statistics import mean

t.set_num_threads(1)


def dataset(fresh):
    def triples(name):
        return [
            line.split()
            for line in Path("data/" + name + ".txt").read_text().splitlines()
        ]

    train = triples("train")
    entities = sorted({e for h, r, z in train for e in (h, z)})
    relations = sorted({r for h, r, z in train})

    def encode(rows):
        a = t.zeros(len(relations), len(entities), len(entities), dtype=t.bool)
        for h, r, z in rows:
            a[relations.index(r), entities.index(h), entities.index(z)] = True
        return a

    y = encode(train)
    v = encode(triples("valid"))
    test = encode(triples("test")) if fresh else v
    return entities, relations, y, test, y | v | test


def rotate(e, phase):
    a, b = e.chunk(2, -1)
    return t.cat(
        [a * phase.cos() - b * phase.sin(), a * phase.sin() + b * phase.cos()], -1
    )


def score(m, e, r, core):
    if m == "rotate":
        h = rotate(e, r[:, None])
        return 6 - (h[:, :, None] - e).reshape(len(r), len(e), len(e), 2, 8).norm(
            dim=-2
        ).sum(-1)
    if m == "pair":
        a, b = r.chunk(2, -1)
        z = F.normalize(e)
        return 3 - ((z * a[:, None])[:, :, None] - z * b[:, None, None]).abs().sum(-1)
    w = r if m == "full" else r @ core[0]
    return e @ w.reshape(-1, 16, 16) @ e.T


def fit(seed, m, y):
    t.manual_seed(seed)

    def param(*shape):
        return (t.randn(*shape) * 0.2).requires_grad_()

    e = param(y.size(1), 16)
    r = param(len(y), dict(pair=32, rotate=8, full=256, tucker=4)[m])
    core = [param(4, 256)] if m == "tucker" else []
    opt = t.optim.Adam([e, r] + core, lr=0.03)
    weight = (~y).sum() / y.sum()
    for _ in range(200):
        opt.zero_grad()
        F.binary_cross_entropy_with_logits(
            score(m, e, r, core), y.float(), pos_weight=weight
        ).backward()
        opt.step()
    return e.detach(), r.detach(), [a.detach() for a in core]


def compress(r, k, p):
    if not k:
        return [r]
    v = t.linalg.svd(r[::2], full_matrices=False).Vh[:k]
    c = r @ v.T
    if not p:
        return [v, c]
    diff = r - c @ v
    ids = diff.abs().topk(p, dim=1).indices
    return [v, c, ids.byte(), diff.gather(1, ids)]


def decode(a):
    if len(a) == 1:
        return a[0]
    d = a[1] @ a[0]
    if len(a) == 4:
        d.scatter_add_(1, a[2].long(), a[3])
    return d


def codec(meta, xs):
    meta = dict(
        meta, shapes=[list(a.shape) for a in xs], width=[a.element_size() for a in xs]
    )
    header = json.dumps(meta, separators=(",", ":")).encode()
    assert len(header) <= 2048
    blob = header.ljust(2048) + b"".join(a.numpy().tobytes() for a in xs)
    start = clock()
    h = json.loads(blob[:2048])
    i = 2048
    out = []
    for s, k in zip(h["shapes"], h["width"]):
        j = i + int(np.prod(s)) * k
        out.append(
            t.frombuffer(
                bytearray(blob[i:j]), dtype=t.float32 if k == 4 else t.uint8
            ).reshape(s)
        )
        i = j
    assert i == len(blob) and all(t.equal(a, b) for a, b in zip(xs, out))
    return out, len(blob), hashlib.sha256(blob).hexdigest(), clock() - start


def ranks(scores, test, known):
    pieces = []
    for x, y, f in [(scores, test, known), (scores.mT, test.mT, known.mT)]:
        r, h, z = y.nonzero(as_tuple=True)
        true = x[r, h, z, None]
        other = x[r, h].masked_fill(f[r, h], -t.inf)
        rank = 1 + (other > true).sum(1) + 0.5 * (other == true).sum(1)
        pieces.append(t.stack([r, rank]))
    return t.cat(pieces, 1)


def metrics(s, test, known, y):
    r, a = ranks(s, test, known)
    idx = r.long()

    def avg(mask):
        return float((1 / a[mask]).mean()) if mask.any() else None

    fan = (y.sum(2) > 1).any(1).int() * 2 + (y.sum(1) > 1).any(1).int()
    symmetric = (y & y.mT).any((1, 2))
    return dict(
        mrr=float((1 / a).mean()),
        hits1=float((a <= 1).float().mean()),
        hits10=float((a <= 10).float().mean()),
        target=avg(idx % 2 == 1),
        source=avg(idx % 2 == 0),
        reciprocal=avg(symmetric[idx]),
        **{f"fan{i}": avg(fan[idx] == i) for i in range(4)},
    )


def run(seed, fresh):
    entities, relations, y, test, known = dataset(fresh)
    rows = []
    for m in ["rotate", "pair", "full", "tucker"]:
        start = clock()
        e, r, core = fit(seed, m, y)
        elapsed = clock() - start
        for k, p in [(0, 0)] + [(k, p) for k in (2, 4) for p in (0, 2, 4)]:
            start = clock()
            a = compress(r, k, p)
            build = clock() - start
            xs, size, h, cold = codec(
                dict(method=m, entities=entities, relations=relations, k=k, p=p),
                [e] + core + a,
            )
            start = clock()
            d = decode(xs[1 + len(core) :])
            cold += clock() - start
            t.testing.assert_close(d, decode(a))
            start = clock()
            for _ in range(20):
                s = score(m, xs[0], d, xs[1 : 1 + len(core)])
            wall = (clock() - start) / 20
            drift = (
                float((s - score(m, rotate(e, t.tensor(0.37)), d, core)).abs().max())
                if m == "rotate"
                else 0.0
            )
            rows.append(
                dict(
                    seed=seed,
                    method=m,
                    k=k,
                    private=p,
                    **metrics(s, test, known, y),
                    error=float((d - r).norm() / r.norm()),
                    target_error=float((d - r)[1::2].norm() / r[1::2].norm()),
                    bytes=size,
                    relation_bytes=size - 2048 - e.numel() * 4,
                    fit_s=elapsed,
                    build_s=build,
                    cold_s=cold,
                    warm_s=wall,
                    scores_s=y.numel() / wall,
                    scores=y.numel(),
                    updates=200,
                    train=int(y.sum()),
                    test=int(test.sum()),
                    drift=drift,
                    sha256=h,
                )
            )
    return rows


def decision(rows):
    def avg(m, k=0, p=0, key="mrr"):
        return mean(
            r[key] for r in rows if (r["method"], r["k"], r["private"]) == (m, k, p)
        )

    if max(r["drift"] for r in rows) > 1e-5 or avg("pair") < 0.25:
        return "NOT ESTABLISHED"
    size = avg("pair", 4, 2, "bytes")
    good = (
        size < avg("pair", key="bytes")
        and all(
            avg("pair", 4, 2, key) >= avg("pair", key=key) - 0.01
            for key in ["mrr", "target"]
        )
        and all(
            avg("pair", 4, 2) > avg(m)
            for m in ["pair", "rotate", "full", "tucker"]
            if avg(m, key="bytes") <= size
        )
    )
    return "PROMISING" if good else "FAIL"


if __name__ == "__main__":
    mode = sys.argv[1]
    rows = []
    for seed in json.loads(Path("PROTOCOL.json").read_text())[mode]["worlds_or_seeds"]:
        rows.extend(run(seed, mode == "fresh"))
        print(seed, decision(rows), flush=True)
        Path("runs/" + mode + ".json").write_text(json.dumps(rows, indent=2))
    if mode == "fresh":
        with open("RESULTS_CORE.csv", "w") as f:
            w = csv.DictWriter(f, rows[0], lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
