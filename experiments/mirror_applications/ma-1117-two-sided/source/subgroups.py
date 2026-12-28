from kg import t, F, dataset, ranks, codec, clock, Path, sys, json, csv, mean, score
from domain import split

methods = ["pair", "scalar", "vector", "basis", "gate", "view", "rotate"]


def hold(e, y, seed):
    g = split(e, y, seed)[0]
    code = 4 * t.minimum(g[:, None], g) + t.maximum(g[:, None], g)
    mask = t.zeros_like(y)
    rng = t.Generator().manual_seed(seed)
    for i, a in enumerate(y):
        choices = code[a].unique()
        if len(choices) > 1:
            mask[i] = code == choices[t.randint(len(choices), (1,), generator=rng)]
    return g, mask


def scores(m, p):
    e, r, *rest = p
    if m == "rotate":
        return score(m, e, r, [])
    if m in ("basis", "gate", "view"):
        r = r @ rest.pop(0)
    h, v = r.chunk(2, 1)
    a = b = F.normalize(e)
    if rest:
        w, g = rest
        a = a * (1 + w[0, g.long()])
        b = b * (1 + w[1, g.long()])
    return 3 - ((a * h[:, None])[:, :, None] - b * v[:, None, None]).abs().sum(-1)


def replay(seed, fresh):
    e, r, y, v, known = dataset(fresh)
    g, mask = hold(e, y, seed)
    test = (y if fresh else v) & mask
    train = y & ~mask
    count = train.sum((1, 2))
    types = (
        2 * (count > 1.5 * train.any(2).sum(1)).int()
        + (count > 1.5 * train.any(1).sum(1)).int()
    )
    truth = y[~mask].float()
    weight = (1 - truth).sum() / truth.sum()
    rows = []
    for m in ("view", "pair", "gate"):
        t.manual_seed(seed)
        shared = m in ("basis", "gate", "view")
        p = [
            t.randn(len(e), 16) * 0.2,
            t.randn(len(r), 8 if shared or m == "rotate" else 32) * 0.2,
        ]
        if shared:
            p.append(t.randn(8, 32) * 0.2)
        extras = []
        if m in ("scalar", "vector", "gate", "view"):
            p.append(t.zeros(2, 4, 1 if m in ("scalar", "gate") else 16))
            extras = [g.byte()]
        opt = t.optim.Adam([x.requires_grad_() for x in p], lr=0.03)
        start = clock()
        for _ in range(200):
            opt.zero_grad()
            F.binary_cross_entropy_with_logits(
                scores(m, p + extras)[~mask], truth, pos_weight=weight
            ).backward()
            opt.step()
        elapsed = clock() - start
        p = [x.detach() for x in p] + extras
        xs, size, h, cold = codec(dict(method=m, entities=e, relations=r), p)
        start = clock()
        for _ in range(10):
            s = scores(m, xs)
        wall = (clock() - start) / 10
        assert t.equal(s, scores(m, p))
        idx, rank = ranks(s, test, known)
        original = next(
            a
            for a in json.loads(Path("runs/fresh.json").read_text())
            if a["seed"] == seed and a["method"] == m
        )
        assert h == original["sha256"]
        for j in range(len(r)):
            if types[j] == 2 and (idx == j).any():
                rows.append(
                    dict(
                        seed=seed,
                        relation=r[j],
                        method=m,
                        n=int((idx == j).sum()),
                        mrr=float(rank[idx == j].reciprocal().mean()),
                    )
                )
    return rows


if __name__ == "__main__":
    a = [r for s in (111701, 111702, 111703) for r in replay(s, True)]
    Path("runs/subgroups.json").write_text(json.dumps(a, indent=2))
    for r in a:
        if r["method"] == "view":
            print(
                r["seed"],
                r["relation"],
                r["n"],
                [
                    round(x["mrr"], 3)
                    for x in a
                    if x["seed"] == r["seed"] and x["relation"] == r["relation"]
                ],
            )
